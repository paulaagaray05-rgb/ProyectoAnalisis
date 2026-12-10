"""
Persona 3: Swin V2 Tiny + Grad-CAM sobre RSNA Pneumonia (DICOM).

Tres fases:
  python swinv2_rsna.py prepare  --root RUTA_RSNA
  python swinv2_rsna.py train    --tag swinv2_sin_gan
  python swinv2_rsna.py train    --tag swinv2_con_gan --gan_dir RUTA_PNG_SINTETICAS
  python swinv2_rsna.py gradcam  --tag swinv2_sin_gan --ids_file ids_persona2.csv

Requisitos:
  pip install timm pydicom grad-cam scikit-learn pandas tqdm matplotlib
"""
import os, json, random, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

SEED = 42
IMG = 256
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "swinv2_tiny_window8_256"


# ----------------------------------------------------------------- utilidades
def seed_everything(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init(worker_id):
    np.random.seed(SEED + worker_id)
    random.seed(SEED + worker_id)


tf_train = T.Compose([T.Resize((IMG, IMG)), T.RandomHorizontalFlip(),
                      T.RandomRotation(5), T.ToTensor(), T.Normalize(MEAN, STD)])
tf_eval = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])


class CXRDataset(Dataset):
    """df con columnas: patientId, path, label"""

    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["path"]).convert("RGB")  # 1 canal -> 3 canales
        return self.tf(img), torch.tensor(r["label"], dtype=torch.float32), r["patientId"]


def make_loader(df, tf, bs, shuffle=False, drop_last=False):
    g = torch.Generator()
    g.manual_seed(SEED)
    return DataLoader(CXRDataset(df, tf), bs, shuffle=shuffle, drop_last=drop_last,
                      num_workers=2, pin_memory=True, worker_init_fn=worker_init, generator=g)


def make_model(pretrained=True):
    import timm
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=1)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ids, ys, ps = [], [], []
    for x, y, pid in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            logits = model(x.to(DEVICE)).squeeze(1)
        ps += torch.sigmoid(logits.float()).cpu().tolist()
        ys += y.tolist()
        ids += list(pid)
    return ids, np.array(ys), np.array(ps)


# -------------------------------------------------------------------- prepare
def load_dicom(path):
    import pydicom
    ds = pydicom.dcmread(path)
    a = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        a = a.max() - a
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return Image.fromarray((a * 255).astype(np.uint8))



def cmd_prepare(a):
    from tqdm import tqdm

    train = pd.read_csv("/kaggle/working/train.csv")
    val = pd.read_csv("/kaggle/working/val.csv")
    test = pd.read_csv("/kaggle/working/test.csv")

    df = pd.concat([
        train.assign(split="train"),
        val.assign(split="val"),
        test.assign(split="test")
    ], ignore_index=True)

    df = df.rename(columns={"Target": "label"})

    df["dcm"] = (
        a.root + "/stage_2_train_images/" +
        df["patientId"] + ".dcm"
    )

    os.makedirs(a.work, exist_ok=True)

    df[["patientId", "label", "split"]].to_csv(
        f"{a.work}/splits.csv", index=False
    )

    cache = f"{a.work}/png256"
    os.makedirs(cache, exist_ok=True)

    for pid, p in tqdm(
        zip(df.patientId, df.dcm),
        total=len(df),
        desc="DICOM -> PNG 256"
    ):
        out = f"{cache}/{pid}.png"

        if not os.path.exists(out):
            load_dicom(p).resize(
                (IMG, IMG), Image.BILINEAR
            ).save(out)

    print(df.split.value_counts())
    print("Prevalencia:", df.label.mean())

# ---------------------------------------------------------------------- train
def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def sens_spec(y, p, thr):
    pred = p >= thr
    tp = np.sum((pred == 1) & (y == 1)); fn = np.sum((pred == 0) & (y == 1))
    tn = np.sum((pred == 0) & (y == 0)); fp = np.sum((pred == 1) & (y == 0))
    return dict(sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                accuracy=(tp + tn) / len(y))



def load_split_dfs(a):

    cache = f"{a.work}/png256"

    train = pd.read_csv("/kaggle/working/train.csv")
    val = pd.read_csv("/kaggle/working/val.csv")
    test = pd.read_csv("/kaggle/working/test.csv")

    for df in [train, val, test]:
        df["label"] = df["Target"].astype(float)
        df["path"] = cache + "/" + df["patientId"] + ".png"

    return train, val, test


def cmd_train(a):
    seed_everything()
    train_df, val_df, test_df = load_split_dfs(a)

    if a.gan_dir:  # sinteticas SOLO en train
        files = sorted(f for f in os.listdir(a.gan_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        synth = pd.DataFrame({"patientId": ["synth_" + os.path.splitext(f)[0] for f in files],
                              "path": [os.path.join(a.gan_dir, f) for f in files],
                              "label": 1, "split": "train"})
        train_df = pd.concat([train_df, synth], ignore_index=True)
        print(f"Anadidas {len(synth)} imagenes sinteticas a train")

    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    dl_tr = make_loader(train_df, tf_train, a.bs, shuffle=True, drop_last=True)
    dl_va = make_loader(val_df, tf_eval, a.bs * 2)
    dl_te = make_loader(test_df, tf_eval, a.bs * 2)

    # Cargar el mejor modelo entrenado SIN GAN
    model = make_model(pretrained=False).to(DEVICE)

    model.load_state_dict(
        torch.load(
            "/kaggle/working/resultados/swinv2_sin_gan_best.pth",
            map_location=DEVICE
        )
    )
    print("Modelo sin GAN cargado correctamente")
    
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    pw = torch.tensor(a.pos_weight, device=DEVICE) if a.pos_weight else None
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    os.makedirs(a.out, exist_ok=True)
    best_path = f"{a.out}/{a.tag}_best.pth"
    hist, best_auc = [], 0.0

    for ep in range(a.epochs):
        model.train()
        tl = 0.0
        for x, y, _ in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item()
        sched.step()

        _, yv, pv = predict(model, dl_va)
        auc = roc_auc_score(yv, pv)
        pv_c = np.clip(pv, 1e-7, 1 - 1e-7)
        vl = float(-np.mean(yv * np.log(pv_c) + (1 - yv) * np.log(1 - pv_c)))
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(dl_tr), val_loss=vl, val_auc=auc))
        print(hist[-1])
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), best_path)

    pd.DataFrame(hist).to_csv(f"{a.out}/{a.tag}_curvas.csv", index=False)
    plot_curves(pd.DataFrame(hist), f"{a.out}/{a.tag}_curvas.png")

    # Evaluacion con el MEJOR modelo
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    _, yv, pv = predict(model, dl_va)
    thr = youden_threshold(yv, pv)  # umbral elegido en validacion

    ids, yt, yp = predict(model, dl_te)
    pd.DataFrame({"patientId": ids, "y_true": yt.astype(int), "y_prob": yp}) \
        .to_csv(f"{a.out}/{a.tag}_test_preds.csv", index=False)  # columnas exactas

    metrics = dict(best_val_auc=best_auc, test_auc=float(roc_auc_score(yt, yp)),
                   threshold_val_youden=thr, **sens_spec(yt, yp, thr))
    json.dump(metrics, open(f"{a.out}/{a.tag}_metrics.json", "w"), indent=2)
    print(metrics)
    print(f"\nSube a Kaggle Dataset: {best_path}")


def plot_curves(h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h.epoch, h.val_auc); ax[1].set_title("Val AUC"); ax[1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# -------------------------------------------------------------------- gradcam
def reshape_transform(t):
    # timm reciente: (B, H, W, C). Versiones antiguas: (B, L, C)
    if t.dim() == 3:
        B, L, C = t.shape
        s = int(L ** 0.5)
        t = t.reshape(B, s, s, C)
    return t.permute(0, 3, 1, 2)


def read_ids(path):
    if path.endswith(".csv"):
        d = pd.read_csv(path)
        col = "patientId" if "patientId" in d.columns else d.columns[0]
        return d[col].astype(str).tolist()
    return [l.strip() for l in open(path) if l.strip()]


def cmd_gradcam(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    seed_everything()
    _, _, test_df = load_split_dfs(a)
    ids = read_ids(a.ids_file)
    sub = test_df[test_df.patientId.isin(ids)]
    missing = set(ids) - set(sub.patientId)
    if missing:
        print(f"AVISO: {len(missing)} patientId no estan en Test (revisa el split): {list(missing)[:5]}")

    model = make_model(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(f"{a.out}/{a.tag}_best.pth", map_location=DEVICE))
    model.eval()

    # Capa objetivo. "last": salida del ultimo bloque (8x8). "prev": penultima etapa (16x16)
    stage = model.layers[-1] if a.layer == "last" else model.layers[-2]
    target_layers = [stage.blocks[-1]]
    cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform)

    preds = None
    pp = f"{a.out}/{a.tag}_test_preds.csv"
    if os.path.exists(pp):
        preds = pd.read_csv(pp).set_index("patientId")

    boxes = pd.read_csv(f"{a.root}/stage_2_train_labels.csv") if a.root else None
    out_dir = f"{a.out}/gradcam_{a.tag}"
    os.makedirs(out_dir, exist_ok=True)

    for _, r in sub.iterrows():
        pil = Image.open(r["path"]).convert("RGB").resize((IMG, IMG))
        x = tf_eval(pil).unsqueeze(0).to(DEVICE)
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(0)])[0]  # clase positiva
        vis = show_cam_on_image(np.array(pil) / 255.0, g, use_rgb=True)
        Image.fromarray(vis).save(f"{out_dir}/{r['patientId']}.png")

        # Figura: original (+ cajas reales) | Grad-CAM
        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(pil, cmap="gray"); ax[0].set_title("Original"); ax[0].axis("off")
        if boxes is not None:
            b = boxes[(boxes.patientId == r["patientId"]) & (boxes.Target == 1)]
            for _, bb in b.iterrows():
                s = IMG / 1024
                ax[0].add_patch(plt.Rectangle((bb.x * s, bb.y * s), bb.width * s, bb.height * s,
                                              fill=False, edgecolor="lime", linewidth=2))
        ax[1].imshow(vis); ax[1].axis("off")
        t = f"Swin V2 | y_true={int(r['label'])}"
        if preds is not None and r["patientId"] in preds.index:
            t += f" | p={preds.loc[r['patientId'], 'y_prob']:.2f}"
        ax[1].set_title(t)
        plt.tight_layout()
        plt.savefig(f"{out_dir}/{r['patientId']}_fig.png", dpi=150)
        plt.close()

    print(f"Guardado en {out_dir} ({len(sub)} casos)")


# ----------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "train", "gradcam"])
    p.add_argument("--root", default="/kaggle/input/competitions/rsna-pneumonia-detection-challenge")
    p.add_argument("--work", default="/kaggle/working", help="splits.csv y png256")
    p.add_argument("--out", default="/kaggle/working/resultados")
    p.add_argument("--splits", default=None, help="splits.csv compartido ya existente")
    p.add_argument("--tag", default="swinv2_sin_gan")
    p.add_argument("--gan_dir", default=None, help="carpeta con PNG sinteticos (solo train)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--pos_weight", type=float, default=None, help="p.ej. 3.3 si hay desbalance")
    p.add_argument("--ids_file", default="ids_persona2.csv")
    p.add_argument("--layer", choices=["last", "prev"], default="last")
    a = p.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "gradcam": cmd_gradcam}[a.cmd](a)


if __name__ == "__main__":
    main()
