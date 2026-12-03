import os, sys, time, json, random
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, f1_score
import matplotlib.pyplot as plt

# Reutilizamos tu función de normalizar_224.py
sys.path.insert(0, "/kaggle/working/ProyectoAnalisis")
from normalizar_224 import leer_y_redimensionar_224

# ================== CONFIGURACIÓN ==================
SEED = 42
DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"
IMG_DIR = os.path.join(DATA_DIR, "stage_2_train_images")
OUT_DIR = "/kaggle/working"
MAX_EPOCHS = 20
MAX_MINUTES = 10        # tope de tiempo de ENTRENAMIENTO (la carga de datos no cuenta)
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 4
# ===================================================

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


# ---------- Datos: se leen de los CSV de dividir_datos.py ----------
def cargar(nombre):
    """Devuelve X (N,224,224) uint8 e y (N,). La primera vez lee los DICOM y guarda una caché .npy."""
    df = pd.read_csv(f"{OUT_DIR}/{nombre}.csv")
    y = df["Target"].values.astype(np.int64)
    ruta_x = f"{OUT_DIR}/X_{nombre}.npy"
    if os.path.exists(ruta_x):
        X = np.load(ruta_x)
    else:
        paths = [os.path.join(IMG_DIR, f"{pid}.dcm") for pid in df["patientId"]]
        t = time.time()
        with Pool(os.cpu_count()) as pool:                      # lectura en paralelo
            X = np.stack(pool.map(leer_y_redimensionar_224, paths, chunksize=64))
        np.save(ruta_x, X)
        print(f"{nombre}: {len(X)} imágenes leídas en {(time.time()-t)/60:.1f} min (caché guardada)")
    return X, y

# Primero se cargan en CPU (antes de tocar la GPU) y luego se mueven
Xtr_np, ytr_np = cargar("train")
Xva_np, yva_np = cargar("val")
Xte_np, yte_np = cargar("test")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
usar_amp = device.type == "cuda"
print("Dispositivo:", device, torch.cuda.get_device_name(0) if usar_amp else "(sin GPU: será más lento)")

def a_tensor(X, y):
    return torch.from_numpy(X).unsqueeze(1).to(device), torch.from_numpy(y).float().to(device)

Xtr, ytr = a_tensor(Xtr_np, ytr_np)
Xva, yva = a_tensor(Xva_np, yva_np)
Xte, yte = a_tensor(Xte_np, yte_np)
print(f"train {tuple(Xtr.shape)} | val {tuple(Xva.shape)} | test {tuple(Xte.shape)}")

def lotes(X, y, batch, barajar):
    idx = torch.randperm(len(X), device=X.device) if barajar else torch.arange(len(X), device=X.device)
    for i in range(0, len(X), batch):
        b = idx[i:i + batch]
        yield X[b].float() / 255.0, y[b]          # normalización 'scratch': [0, 1]


# ---------- Modelo ----------
def bloque(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(bloque(1, 16), bloque(16, 32), bloque(32, 64), bloque(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, 1))
    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)

modelo = CNN().to(device)
print("Parámetros:", sum(p.numel() for p in modelo.parameters()))

crit = nn.BCEWithLogitsLoss()
opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scaler = torch.amp.GradScaler("cuda", enabled=usar_amp)


@torch.no_grad()
def predecir(X, y):
    modelo.eval(); probs = []
    for xb, _ in lotes(X, y, 256, False):
        with torch.autocast(device_type=device.type, enabled=usar_amp):
            probs.append(torch.sigmoid(modelo(xb)).float().cpu())
    return torch.cat(probs).numpy()


# ---------- Entrenamiento ----------
t0 = time.time(); mejor_auc = -1.0; sin_mejora = 0; hist = []
for epoca in range(1, MAX_EPOCHS + 1):
    modelo.train(); perdida = torch.zeros((), device=device)
    for xb, yb in lotes(Xtr, ytr, BATCH_SIZE, True):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=usar_amp):
            loss = crit(modelo(xb), yb)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        perdida += loss.detach() * len(xb)
    perdida = perdida.item() / len(Xtr)

    p_val = predecir(Xva, yva)
    auc_val = roc_auc_score(yva.cpu().numpy(), p_val)
    hist.append({"epoca": epoca, "loss_train": perdida, "auc_val": auc_val})
    minutos = (time.time() - t0) / 60
    print(f"Época {epoca:2d} | loss train {perdida:.4f} | AUC val {auc_val:.4f} | {minutos:.1f} min", flush=True)

    if auc_val > mejor_auc:
        mejor_auc, sin_mejora = auc_val, 0
        torch.save(modelo.state_dict(), f"{OUT_DIR}/cnn_best.pt")
    else:
        sin_mejora += 1
    if sin_mejora >= PATIENCE:
        print("Early stopping: el AUC de validación no mejora."); break
    if minutos >= MAX_MINUTES:
        print(f"Tope de {MAX_MINUTES} min alcanzado."); break


# ---------- Evaluación final ----------
modelo.load_state_dict(torch.load(f"{OUT_DIR}/cnn_best.pt", map_location=device))
yv, yt = yva.cpu().numpy(), yte.cpu().numpy()
p_val, p_test = predecir(Xva, yva), predecir(Xte, yte)

# Umbral elegido en VALIDACIÓN (máx. sensibilidad + especificidad), nunca en test
fpr, tpr, thr = roc_curve(yv, p_val)
umbral_val = float(thr[np.argmax(tpr - fpr)])

def metricas(y, p, umbral):
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"umbral": round(float(umbral), 3),
            "sensibilidad": tp / (tp + fn), "especificidad": tn / (tn + fp),
            "precision": tp / (tp + fp) if (tp + fp) else 0.0, "f1": f1_score(y, pred),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

auc_test = roc_auc_score(yt, p_test)
res = {"auc_test": auc_test, "test_umbral_0.5": metricas(yt, p_test, 0.5),
       "test_umbral_val": metricas(yt, p_test, umbral_val),
       "minutos_entrenamiento": (time.time() - t0) / 60}
print("\n===== RESULTADOS EN TEST =====")
print(f"AUC-ROC: {auc_test:.4f}")
for k in ["test_umbral_0.5", "test_umbral_val"]:
    m = res[k]
    print(f"{k}: umbral={m['umbral']} sens={m['sensibilidad']:.3f} esp={m['especificidad']:.3f} "
          f"prec={m['precision']:.3f} F1={m['f1']:.3f}")

json.dump({"historial": hist, **res}, open(f"{OUT_DIR}/cnn_resultados.json", "w"), indent=2)

# ---------- Figura ----------
m = res["test_umbral_val"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot([h["epoca"] for h in hist], [h["loss_train"] for h in hist], "o-", color="crimson", label="loss train")
ax[0].set_xlabel("Época"); ax[0].set_ylabel("Loss (train)", color="crimson")
ax2 = ax[0].twinx()
ax2.plot([h["epoca"] for h in hist], [h["auc_val"] for h in hist], "s-", color="steelblue")
ax2.set_ylabel("AUC (val)", color="steelblue"); ax[0].set_title("Curvas de entrenamiento")
f, t, _ = roc_curve(yt, p_test)
ax[1].plot(f, t, color="darkorange", label=f"AUC = {auc_test:.3f}"); ax[1].plot([0, 1], [0, 1], "k--")
ax[1].set_xlabel("1 - Especificidad"); ax[1].set_ylabel("Sensibilidad"); ax[1].set_title("Curva ROC (test)"); ax[1].legend()
cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
ax[2].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax[2].text(j, i, v, ha="center", va="center", fontsize=13)
ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["No neumonía", "Neumonía"])
ax[2].set_yticks([0, 1]); ax[2].set_yticklabels(["No neumonía", "Neumonía"])
ax[2].set_xlabel("Predicción"); ax[2].set_ylabel("Real"); ax[2].set_title(f"Matriz de confusión (umbral {m['umbral']})")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/cnn_resultados.png", dpi=150); plt.close(fig)
print("Figura guardada en cnn_resultados.png")