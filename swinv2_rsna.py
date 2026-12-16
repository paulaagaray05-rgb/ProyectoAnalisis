"""
/////usando////
!rm -rf ProyectoAnalisis
!git config --global user.name luciaaa123
!git config --global user.email lucia.coloma24@gmail.com
!git clone https://github.com/paulaagaray05-rgb/ProyectoAnalisis.git

///ejecutar para entrenar el modelo Swin V2 sin GAN 

!python /kaggle/working/ProyectoAnalisis/swinv2_rsna.py train \
    --tag swinv2_sin_gan \
    --train_npy /kaggle/working/X_train_clahe.npy \
    --val_npy /kaggle/working/X_val_clahe.npy \
    --test_npy /kaggle/working/X_test_clahe.npy \
    --y_train_npy /kaggle/working/y_train.npy \
    --y_val_npy /kaggle/working/y_val.npy \
    --y_test_npy /kaggle/working/y_test.npy \
    --test_csv /kaggle/working/test.csv

///ejecutar para entrenar el modelo Swin V2 con GAN

    !python /kaggle/working/ProyectoAnalisis/swinv2_rsna.py train \
    --tag swinv2_con_gan \
    --train_npy /kaggle/working/X_train_clahe.npy \
    --val_npy /kaggle/working/X_val_clahe.npy \
    --test_npy /kaggle/working/X_test_clahe.npy \
    --y_train_npy /kaggle/working/y_train.npy \
    --y_val_npy /kaggle/working/y_val.npy \
    --y_test_npy /kaggle/working/y_test.npy \
    --synth_npy /kaggle/working/X_synth.npy \
    --test_csv /kaggle/working/test.csv
"""
import os, json, random, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms as T
from sklearn.metrics import roc_auc_score, roc_curve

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


# Transformaciones sin rotaciones ni volteos
tf_train = T.Compose([
    T.Resize((IMG, IMG)),
    T.ToTensor(),
    T.Normalize(MEAN, STD)
])

tf_eval = T.Compose([
    T.Resize((IMG, IMG)),
    T.ToTensor(),
    T.Normalize(MEAN, STD)
])

def detect_mode(X):
    """Detecta UNA vez el rango de valores del array (no por imagen)."""
    if X.dtype == np.uint8:
        return "byte"
    s = np.asarray(X[:256])
    mn, mx = float(s.min()), float(s.max())
    if mn < 0:
        if mn >= -1.0001 and mx <= 1.0001:
            print("AVISO: array en rango [-1, 1] (tipico de GAN con tanh); se reescala a [0, 255]")
            return "tanh"
        raise ValueError(f"Rango de valores no soportado: min={mn}, max={mx}")
    return "unit" if mx <= 1.0001 else "byte"


def array_to_pil(img, mode):
    """HW, HWC o CHW (1 o 3 canales) -> PIL RGB (3 canales)."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = img.transpose(1, 2, 0)          # CHW -> HWC
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img[..., 0]                     # HW1 -> HW
    img = img.astype(np.float32)
    if mode == "tanh":
        img = (img + 1.0) / 2.0 * 255.0
    elif mode == "unit":
        img = img * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(img).convert("RGB")


class ArrayDataset(Dataset):
    def __init__(self, X, y, tf):
        self.X = X
        self.y = np.asarray(y).reshape(-1).astype(np.float32)
        assert len(self.X) == len(self.y), f"X ({len(self.X)}) e y ({len(self.y)}) no coinciden"
        self.tf = tf
        self.mode = detect_mode(X)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        pil = array_to_pil(self.X[i], self.mode)
        return self.tf(pil), torch.tensor(self.y[i], dtype=torch.float32)


def make_loader(ds, bs, shuffle=False, drop_last=False):
    g = torch.Generator()
    g.manual_seed(SEED)

    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=2,
        pin_memory=True,
        worker_init_fn=worker_init,
        generator=g,
        persistent_workers=True
    )


def make_model(pretrained=True):
    import timm
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=1)


@torch.no_grad()
def predict(model, loader):
    """Devuelve (y_true, y_prob) en el MISMO orden que el array (sin shuffle)."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            logits = model(x.to(DEVICE)).squeeze(1)
        ps.extend(torch.sigmoid(logits.float()).cpu().tolist())
        ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


def load_ids(a, n):
    """patientId de Test, en el mismo orden que X_test (ver test.csv de dividir_datos.py)."""
    d = pd.read_csv(a.test_csv)
    assert len(d) == n, (f"{a.test_csv} tiene {len(d)} filas pero X_test tiene {n}. "
                         "El orden/tamano debe coincidir con X_test de Persona 1.")
    return d["patientId"].astype(str).tolist()


# ---------------------------------------------------------------------- train
def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def sens_spec(y, p, thr):
    pred = p >= thr
    tp = np.sum((pred == 1) & (y == 1)); fn = np.sum((pred == 0) & (y == 1))
    tn = np.sum((pred == 0) & (y == 0)); fp = np.sum((pred == 1) & (y == 0))
    return dict(sensitivity=float(tp / max(tp + fn, 1)),
                specificity=float(tn / max(tn + fp, 1)),
                accuracy=float((tp + tn) / len(y)))


def plot_curves(h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h.epoch, h.val_auc); ax[1].set_title("Val AUC"); ax[1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def generar_etiquetas(base="/kaggle/working"):

    import os
    import numpy as np
    import pandas as pd

    # Leer los CSV correctos
    train = pd.read_csv(f"{base}/train_completo.csv")
    val = pd.read_csv(f"{base}/val.csv")
    test = pd.read_csv(f"{base}/test.csv")

    # Obtener etiquetas
    y_train = train["Target"].to_numpy(dtype=np.uint8)
    y_val = val["Target"].to_numpy(dtype=np.uint8)
    y_test = test["Target"].to_numpy(dtype=np.uint8)

    # Comprobar dimensiones
    X_train = np.load(f"{base}/X_train_clahe.npy", mmap_mode="r")
    X_val = np.load(f"{base}/X_val_clahe.npy", mmap_mode="r")
    X_test = np.load(f"{base}/X_test_clahe.npy", mmap_mode="r")

    print("IMÁGENES TRAIN:", len(X_train))
    print("ETIQUETAS TRAIN:", len(y_train))

    assert len(X_train) == len(y_train), "Error: TRAIN no coincide"
    assert len(X_val) == len(y_val), "Error: VAL no coincide"
    assert len(X_test) == len(y_test), "Error: TEST no coincide"

    # Guardar etiquetas
    np.save(f"{base}/y_train.npy", y_train)
    np.save(f"{base}/y_val.npy", y_val)
    np.save(f"{base}/y_test.npy", y_test)

    print("Etiquetas generadas correctamente")
    print("TRAIN:", len(y_train))
    print("VAL:", len(y_val))
    print("TEST:", len(y_test))
def cmd_train(a):
    seed_everything()

    
    
    print("RUTA TRAIN:", a.train_npy)
    print("RUTA ETIQUETAS:", a.y_train_npy)

    X_train = np.load(a.train_npy, mmap_mode="r")
    X_val = np.load(a.val_npy, mmap_mode="r")
    X_test = np.load(a.test_npy, mmap_mode="r")

    y_train = np.load(a.y_train_npy).reshape(-1)
    y_val = np.load(a.y_val_npy).reshape(-1)
    y_test = np.load(a.y_test_npy).reshape(-1)

    print("IMÁGENES TRAIN:", len(X_train))
    print("ETIQUETAS TRAIN:", len(y_train))
    print("\n--- DIMENSIONES ANTES DEL RECORTE ---")
    print("X_train:", len(X_train))
    print("y_train:", len(y_train))


    print("\n--- DIMENSIONES DESPUÉS DEL RECORTE ---")
    print("X_train:", len(X_train))
    print("y_train:", len(y_train))

    print("X_val:", len(X_val), "| y_val:", len(y_val))
    print("X_test:", len(X_test), "| y_test:", len(y_test))

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)


    print("Train:", len(X_train), len(y_train))
    print("Val:", len(X_val), len(y_val))
    print("Test:", len(X_test), len(y_test))

    print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)
    ids_test = load_ids(a, len(X_test))

    ds_train = ArrayDataset(X_train, y_train, tf_train)
    if a.synth_npy:  # sinteticas SOLO en train (cada array conserva su propia escala)
        X_synth = np.load(a.synth_npy, mmap_mode="r")
        ds_synth = ArrayDataset(X_synth, np.ones(len(X_synth)), tf_train)
        ds_train = ConcatDataset([ds_train, ds_synth])
        print("Imagenes GAN anadidas:", len(X_synth))

    dl_tr = make_loader(ds_train, a.bs, shuffle=True, drop_last=True)
    dl_va = make_loader(ArrayDataset(X_val, y_val, tf_eval), a.bs * 2)
    dl_te = make_loader(ArrayDataset(X_test, y_test, tf_eval), a.bs * 2)

    print("DataLoaders creados", flush=True)

    print("Inicializando Swin V2...", flush=True)
    model = make_model(pretrained=True).to(DEVICE)
    print("Modelo Swin V2 inicializado correctamente", flush=True)

    print("Dispositivo:", DEVICE, flush=True)
    print("Numero de parametros:",
        sum(p.numel() for p in model.parameters()), flush=True)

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
        for batch_idx, (x, y) in enumerate(dl_tr):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item()
            if (batch_idx + 1) % 50 == 0:
                print(
                    f"Epoca {ep+1}/{a.epochs} | "
                    f"Lote {batch_idx+1}/{len(dl_tr)} | "
                    f"Loss: {loss.item():.4f}",
                    flush=True
                )
        sched.step()

        yv, pv = predict(model, dl_va)                      # <- 2 valores, no 3
        auc = roc_auc_score(yv, pv)
        pv_c = np.clip(pv, 1e-7, 1 - 1e-7)
        vl = float(-np.mean(yv * np.log(pv_c) + (1 - yv) * np.log(1 - pv_c)))
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(dl_tr), val_loss=vl, val_auc=float(auc)))
        print(hist[-1])

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), best_path)

    h = pd.DataFrame(hist)
    h.to_csv(f"{a.out}/{a.tag}_curvas.csv", index=False)
    plot_curves(h, f"{a.out}/{a.tag}_curvas.png")

    # Evaluacion con el MEJOR modelo
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    yv, pv = predict(model, dl_va)
    thr = youden_threshold(yv, pv)                          # umbral elegido en validacion

    yt, yp = predict(model, dl_te)
    pd.DataFrame({"patientId": ids_test, "y_true": yt.astype(int), "y_prob": yp}) \
        .to_csv(f"{a.out}/{a.tag}_test_preds.csv", index=False)   # columnas exactas

    metrics = {"best_val_auc": float(best_auc), "test_auc": float(roc_auc_score(yt, yp)),
               "threshold_val_youden": thr, **sens_spec(yt, yp, thr)}
    with open(f"{a.out}/{a.tag}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)
    print("Modelo guardado (sube este .pth al Dataset privado):", best_path)


# -------------------------------------------------------------------- gradcam
def reshape_transform(t):
    # Salida de Swin V2: puede ser NHWC o NCHW
    if t.dim() == 4:
        if t.shape[1] < t.shape[-1]:
            # NHWC -> NCHW
            t = t.permute(0, 3, 1, 2)
        # Si ya es NCHW, no hacemos nada

    elif t.dim() == 3:
        # B, L, C -> B, C, H, W
        B, L, C = t.shape
        s = int(L ** 0.5)

        if s * s != L:
            raise ValueError(
                f"No se puede convertir la salida {t.shape} en una cuadrícula cuadrada"
            )

        t = t.reshape(B, s, s, C).permute(0, 3, 1, 2)

    else:
        raise ValueError(f"Dimensiones no compatibles con Grad-CAM: {t.shape}")

    return t.contiguous()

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
    X_test = np.load(a.test_npy, mmap_mode="r")
    y_test = np.load(a.y_test_npy).reshape(-1)
    ids_test = load_ids(a, len(X_test))
    pos = {pid: i for i, pid in enumerate(ids_test)}
    mode = detect_mode(X_test)

    ids = read_ids(a.ids_file)
    missing = [p for p in ids if p not in pos]
    if missing:
        print(f"AVISO: {len(missing)} patientId no estan en Test: {missing[:5]}")
    ids = [p for p in ids if p in pos]

    model = make_model(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(f"{a.out}/{a.tag}_best.pth", map_location=DEVICE))
    model.eval()

    # Selección de la etapa de Swin V2
    if a.layer == "early":
        stage = model.layers[0]       # Aproximadamente 64x64

    elif a.layer == "prev":
        stage = model.layers[-2]      # Aproximadamente 16x16

    else:
        stage = model.layers[-1]      # Aproximadamente 8x8

    target_layer = stage.blocks[-1].norm1

    print("Capa seleccionada:", target_layer)

    cam = GradCAM(
    model=model,
    target_layers=[target_layer],
    reshape_transform=reshape_transform
    )
    preds = None
    pp = f"{a.out}/{a.tag}_test_preds.csv"
    if os.path.exists(pp):
        preds = pd.read_csv(pp).set_index("patientId")

    # Cajas reales (coordenadas en 1024x1024). Solo validas si las imagenes son el resize completo de la radiografia (sin recortes).
    boxes = pd.read_csv(a.boxes_csv) if a.boxes_csv and os.path.exists(a.boxes_csv) else None

    out_dir = f"{a.out}/gradcam_{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    todos = []

    for pid in ids:
        i = pos[pid]
        pil = array_to_pil(X_test[i], mode).resize((IMG, IMG), Image.BILINEAR)
        x = tf_eval(pil).unsqueeze(0).to(DEVICE)
        g = cam(
            input_tensor=x,
            targets=[ClassifierOutputTarget(0)]
        )[0]

        # Evitar valores no válidos
        g = np.nan_to_num(g, nan=0.0)
        g = np.clip(g, 0, 1)

        # Mejorar el contraste visual del mapa
        p_low = np.percentile(g, 5)
        p_high = np.percentile(g, 99)

        if p_high > p_low:
            g_vis = np.clip(
                (g - p_low) / (p_high - p_low),
                0,
                1
            )
            
        else:
            g_vis = g.copy()

        # Guardar el mapa de calor sin radiografía
        plt.imsave(
            f"{out_dir}/{pid}_heatmap.png",
            g_vis,
            cmap="jet",
            vmin=0,
            vmax=1
        )
        # Radiografía original
        img = np.asarray(
            pil.convert("RGB"),
            dtype=np.float32
        ) / 255.0

        # Superposición
        vis = show_cam_on_image(
            img,
            g_vis,
            use_rgb=True,
            image_weight=0.70
        )
        todos.append((pil, pid, vis))

        Image.fromarray(vis).save(f"{out_dir}/{pid}.png")

        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(pil, cmap="gray"); ax[0].set_title("Original"); ax[0].axis("off")
        if boxes is not None:
            s = IMG / 1024
            for _, bb in boxes[(boxes.patientId == pid) & (boxes.Target == 1)].iterrows():
                ax[0].add_patch(plt.Rectangle((bb.x * s, bb.y * s), bb.width * s, bb.height * s,
                                              fill=False, edgecolor="lime", linewidth=2))
        ax[1].imshow(vis); ax[1].axis("off")
        t = f"Swin V2 | y_true={int(y_test[i])}"
        if preds is not None and pid in preds.index:
            t += f" | p={preds.loc[pid, 'y_prob']:.2f}"
        ax[1].set_title(t)
        plt.tight_layout()
        plt.savefig(f"{out_dir}/{pid}_fig.png", dpi=150)
        plt.close()
    # Figura resumen con todos los casos
    n = len(todos)

    if n > 0:
        fig, axes = plt.subplots(n, 3, figsize=(11, 3.7 * n))
        axes = np.atleast_2d(axes)

        for fila_ax, (img, pid, vis) in zip(axes, todos):

            fila_ax[0].imshow(img, cmap="gray")
            fila_ax[0].set_title(f"Original | {pid}")
            fila_ax[0].axis("off")

            fila_ax[1].imshow(vis)
            fila_ax[1].set_title("Grad-CAM")
            fila_ax[1].axis("off")

            fila_ax[2].imshow(img, cmap="gray")
            fila_ax[2].imshow(vis, alpha=0.5)
            fila_ax[2].set_title("Superposición")
            fila_ax[2].axis("off")

        plt.tight_layout()
        plt.savefig(f"{out_dir}/gradcam_resumen.png", dpi=90)
        plt.close(fig)

    print(f"Guardado en {out_dir} ({len(ids)} casos)")


# ----------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "gradcam"])

    
    p.add_argument("--train_npy", default="/kaggle/working/X_train_clahe.npy")
    p.add_argument("--val_npy", default="/kaggle/working/X_val_clahe.npy")
    p.add_argument("--test_npy", default="/kaggle/working/X_test_clahe.npy")
    p.add_argument("--y_train_npy", default="/kaggle/working/y_train.npy")
    p.add_argument("--y_val_npy", default="/kaggle/working/y_val.npy")
    p.add_argument("--y_test_npy", default="/kaggle/working/y_test.npy")

    # patientId de Test, MISMO orden que X_test_clahe.npy
    p.add_argument("--test_csv", default="/kaggle/working/test.csv")
    p.add_argument("--boxes_csv",
                   default="/kaggle/input/rsna-pneumonia-detection-challenge/stage_2_train_labels.csv")

    p.add_argument("--out", default="/kaggle/working/resultados")
    p.add_argument("--tag", default="swinv2_sin_gan")
    p.add_argument("--synth_npy", "--gan_dir", dest="synth_npy", default=None,
                   help="X_synth.npy con imagenes sinteticas de clase positiva (solo train)")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--pos_weight", type=float, default=None)

    p.add_argument("--ids_file", default="casos_gradcam.csv")
    p.add_argument(
    "--layer",
    choices=["last", "prev", "early"],
    default="early"
)

    a = p.parse_args()

    if a.cmd == "train":
        generar_etiquetas()

    {"train": cmd_train, "gradcam": cmd_gradcam}[a.cmd](a)

if __name__ == "__main__":
    main()
