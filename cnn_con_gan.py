"""
cnn_con_gan.py  -  CNN propia de 5 capas convolucionales, CON imagenes sinteticas de la GAN en Train.

Se ejecuta desde el notebook de Kaggle:
    !python -u /kaggle/working/ProyectoAnalisis/cnn_con_gan.py

Necesita (generados por dividir_datos.py y por el script de CLAHE+GAN):
    train_gan.csv, val.csv, test.csv
    X_train_clahe.npy, X_synth.npy, X_val_clahe.npy, X_test_clahe.npy

Val y Test NO llevan imagenes sinteticas: se leen siempre de val.csv / test.csv.

Genera en /kaggle/working/cnn_con_gan/:
    model_best.pth          mejor modelo segun validacion (no el de la ultima epoca)
    historial.csv           train_loss, val_loss, val_auc por epoca
    curvas_perdida.png      curvas de perdida y AUC de validacion
    resultados_test.png     curva ROC y matriz de confusion en Test
    test_predictions.csv    columnas exactas: patientId,y_true,y_prob
    metricas_test.json      metricas en Test
"""
import os
import json
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")                      # sin pantalla: las figuras se guardan en PNG
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix

# ======================= CONFIGURACION =======================
SEED = 42
OUT_DIR = "/kaggle/working"
EXPERIMENTO = "con_gan"
CARPETA = f"{OUT_DIR}/cnn_{EXPERIMENTO}"
IMG_SIZE = 224

# Si en el script de la GAN usaste TARGET_RATIO < 1 el train no queda 50/50: pon True para ponderar la perdida
USAR_POS_WEIGHT = False

EPOCAS = 30
PACIENCIA = 6            # epocas sin mejorar en validacion antes de parar (early stopping)
MAX_MINUTOS = 25         # tope de tiempo de entrenamiento
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4      # regularizacion L2 (AdamW)
SELECCION = "val_auc"    # criterio para guardar model_best.pth: "val_auc" o "val_loss"
# =============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"            # Mixed Precision (autocast) solo con GPU
torch.backends.cudnn.benchmark = True


def set_seed(seed=SEED):
    """Fija todas las semillas para que el entrenamiento sea reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ===================== 1. MODELO: CNN PROPIA DE 5 CAPAS =====================
class CNN5(nn.Module):
    """
    CNN desde cero con 5 capas convolucionales (unos 3,71 M de parametros, como la CNN ligera de la
    literatura revisada). Entrada (B, 1, 224, 224) en [0, 1]. Salida: 1 logit (neumonia si/no).

      5 x [ Conv3x3 -> BatchNorm -> ReLU -> MaxPool2 ]   canales 64-128-256-512-456   (224 -> 7)
      Regularizacion: BatchNorm, Dropout2d suave en las dos ultimas capas, Dropout en la cabeza
                      y weight decay (AdamW).
      Cabeza: GlobalAveragePooling -> Dropout -> Linear(456,128) -> ReLU -> Dropout -> Linear(128,1)

    No lleva sigmoide: se usa BCEWithLogitsLoss (estable con autocast) y se aplica sigmoide al predecir.
    """

    def __init__(self, canales=(64, 128, 256, 512, 456), oculta=128, p_conv=0.1, p_fc=0.4):
        super().__init__()
        bloques, c_in = [], 1
        for i, c in enumerate(canales):
            bloques += [nn.Conv2d(c_in, c, 3, padding=1, bias=False),
                        nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            if i >= 3:
                bloques.append(nn.Dropout2d(p_conv))
            c_in = c
        self.features = nn.Sequential(*bloques)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_fc),
                                  nn.Linear(c_in, oculta), nn.ReLU(inplace=True),
                                  nn.Dropout(0.3), nn.Linear(oculta, 1))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)      # (B,) logits


# ===================== 2. DATOS =====================
def cargar_val_test():
    """Val y Test: SIEMPRE imagenes reales, tal cual salen de val.csv / test.csv."""
    df_va, df_te = pd.read_csv(f"{OUT_DIR}/val.csv"), pd.read_csv(f"{OUT_DIR}/test.csv")
    X_va, X_te = np.load(f"{OUT_DIR}/X_val_clahe.npy"), np.load(f"{OUT_DIR}/X_test_clahe.npy")
    assert len(X_va) == len(df_va) and len(X_te) == len(df_te), "X_*.npy no coincide con su CSV"
    return df_va, X_va, df_te, X_te


def cargar_train_con_gan(df_va, df_te):
    """Train CON sinteticas, segun train_gan.csv. Cada fila se busca en su .npy con (fuente, idx)."""
    tabla = pd.read_csv(f"{OUT_DIR}/train_gan.csv")[["patientId", "Target", "origen", "fuente", "idx"]]
    fuentes = {"X_train_clahe.npy": np.load(f"{OUT_DIR}/X_train_clahe.npy", mmap_mode="r"),
               "X_synth.npy": np.load(f"{OUT_DIR}/X_synth.npy", mmap_mode="r")}

    # ---- Comprobaciones anti-fuga y de coherencia ----
    orig, sint = tabla[tabla["origen"] == "original"], tabla[tabla["origen"] == "gan"]
    assert len(orig) + len(sint) == len(tabla), "Valores de 'origen' inesperados en train_gan.csv"
    assert not orig["patientId"].duplicated().any(), "Pacientes repetidos en Train"
    assert set(orig["patientId"]).isdisjoint(df_va["patientId"]), "FUGA: paciente de Train en Val"
    assert set(orig["patientId"]).isdisjoint(df_te["patientId"]), "FUGA: paciente de Train en Test"
    assert set(df_va["patientId"]).isdisjoint(df_te["patientId"]), "FUGA: paciente en Val y Test"
    assert (sint["Target"] == 1).all(), "Hay sinteticas con Target distinto de 1"
    assert sint["patientId"].astype(str).str.startswith("synth_").all(), "Sinteticas con patientId inesperado"
    assert not any(str(p).startswith("synth_") for p in set(df_va["patientId"]) | set(df_te["patientId"])), \
        "Hay sinteticas en Val/Test"
    for nombre, arr in fuentes.items():
        filas = tabla.loc[tabla["fuente"] == nombre, "idx"]
        assert len(filas) == 0 or filas.max() < len(arr), f"idx fuera de rango en {nombre}"

    # ---- Montar X en el orden de la tabla ----
    X = np.empty((len(tabla), IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    for nombre, arr in fuentes.items():
        m = (tabla["fuente"] == nombre).values
        if m.any():
            X[m] = arr[tabla["idx"].values[m]]
    return X, tabla["Target"].values.astype(np.float32), tabla


def a_gpu(X, y):
    """Mueve las imagenes (uint8) y etiquetas a la GPU. La normalizacion [0,1] se hace por lote."""
    return torch.from_numpy(X).unsqueeze(1).to(DEVICE), torch.from_numpy(y).float().to(DEVICE)


# ===================== 3. EVALUACION Y METRICAS =====================
@torch.no_grad()
def evaluar(modelo, X, y, pos_weight=None, lote=256):
    """Devuelve (loss BCE, probabilidades) en el mismo orden que X."""
    modelo.eval()
    logits = []
    for i in range(0, len(X), lote):
        xb = X[i:i + lote].float().div_(255.0)             # normalizacion [0, 1]
        with torch.autocast(DEVICE.type, enabled=USE_AMP):
            logits.append(modelo(xb).float())
    logits = torch.cat(logits)
    loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight).item()
    return loss, torch.sigmoid(logits).cpu().numpy()


def metricas(y, p, umbral):
    tn, fp, fn, tp = confusion_matrix(y, (p >= umbral).astype(int), labels=[0, 1]).ravel()
    sens, esp = tp / (tp + fn), tn / (tn + fp)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    return {"umbral": round(float(umbral), 4), "sensibilidad": sens, "especificidad": esp,
            "precision": prec, "f1": f1, "accuracy": (tp + tn) / len(y),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ===================== 4. ENTRENAMIENTO =====================
def entrenar(modelo, Xtr, ytr, Xva, yva, pos_weight=None):
    """Entrena, valida cada epoca y guarda el MEJOR modelo segun validacion. Devuelve (historial, mejor_epoca)."""
    g = torch.Generator(device=DEVICE)
    g.manual_seed(SEED)                                     # mismo barajado en cada ejecucion
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    N = len(Xtr)
    hist, mejor, mejor_ep, sin_mejora, t0 = [], -np.inf, 0, 0, time.time()
    for ep in range(1, EPOCAS + 1):
        # ---- entrenamiento ----
        modelo.train()
        perm = torch.randperm(N, device=DEVICE, generator=g)
        suma = torch.zeros((), device=DEVICE)
        for i in range(0, N, BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:                                  # BatchNorm necesita mas de 1 muestra
                continue
            xb, yb = Xtr[b].float().div_(255.0), ytr[b]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=USE_AMP):
                loss = crit(modelo(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            suma += loss.detach() * len(b)
        train_loss = suma.item() / N

        # ---- validacion (imagenes reales, distribucion original) ----
        val_loss, p_val = evaluar(modelo, Xva, yva, pos_weight)
        val_auc = roc_auc_score(yva.cpu().numpy(), p_val)
        sched.step(val_loss)
        minutos = (time.time() - t0) / 60
        hist.append({"epoca": ep, "train_loss": train_loss, "val_loss": val_loss,
                     "val_auc": val_auc, "lr": opt.param_groups[0]["lr"], "minutos": minutos})
        print(f"Epoca {ep:2d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"val_AUC {val_auc:.4f} | {minutos:.1f} min", flush=True)

        # ---- guardar el mejor segun validacion ----
        score = val_auc if SELECCION == "val_auc" else -val_loss
        if score > mejor:
            mejor, mejor_ep, sin_mejora = score, ep, 0
            torch.save(modelo.state_dict(), f"{CARPETA}/model_best.pth")
        else:
            sin_mejora += 1
        if sin_mejora >= PACIENCIA:
            print("Early stopping.")
            break
        if minutos >= MAX_MINUTOS:
            print(f"Tope de {MAX_MINUTOS} min alcanzado.")
            break
    return pd.DataFrame(hist), mejor_ep


# ===================== 5. FIGURAS =====================
def graficar_curvas(hist, mejor_ep, ruta):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(hist["epoca"], hist["train_loss"], "o-", label="train_loss")
    ax[0].plot(hist["epoca"], hist["val_loss"], "s-", label="val_loss")
    ax[0].axvline(mejor_ep, color="gray", ls="--", label=f"mejor epoca ({mejor_ep})")
    ax[0].set_title(f"CNN 5 capas ({EXPERIMENTO}): curvas de perdida")
    ax[0].set_xlabel("Epoca"); ax[0].set_ylabel("Loss (BCE)"); ax[0].legend()
    ax[1].plot(hist["epoca"], hist["val_auc"], "o-", color="darkorange")
    ax[1].axvline(mejor_ep, color="gray", ls="--")
    ax[1].set_title("AUC en validacion"); ax[1].set_xlabel("Epoca"); ax[1].set_ylabel("AUC")
    plt.tight_layout(); plt.savefig(ruta, dpi=150); plt.close(fig)


def graficar_test(y, p, m, auc, ruta):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, color="darkorange", label=f"AUC = {auc:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--")
    ax[0].set_xlabel("1 - Especificidad"); ax[0].set_ylabel("Sensibilidad")
    ax[0].set_title("Curva ROC (Test)"); ax[0].legend()
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, v, ha="center", va="center", fontsize=13)
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["No neumonia", "Neumonia"])
    ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["No neumonia", "Neumonia"])
    ax[1].set_xlabel("Prediccion"); ax[1].set_ylabel("Real")
    ax[1].set_title(f"Matriz de confusion (umbral {m['umbral']})")
    plt.tight_layout(); plt.savefig(ruta, dpi=150); plt.close(fig)


# ===================== MAIN =====================
def main():
    os.makedirs(CARPETA, exist_ok=True)
    set_seed()
    print("Dispositivo:", DEVICE, "| Mixed Precision:", USE_AMP)
    if not USE_AMP:
        print("AVISO: sin GPU el entrenamiento sera muy lento. Activa un acelerador GPU en Kaggle.")

    # Datos
    df_va, X_va, df_te, X_te = cargar_val_test()
    X, y, tabla = cargar_train_con_gan(df_va, df_te)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    n_gan = int((tabla["origen"] == "gan").sum())
    print(f"Train (con GAN): {len(y)} imagenes | neumonia {n_pos} (de ellas {n_gan} sinteticas) | sin neumonia {n_neg}")
    Xtr, ytr = a_gpu(X, y)
    del X
    Xva, yva = a_gpu(X_va, df_va["Target"].values.astype(np.float32))
    Xte, yte = a_gpu(X_te, df_te["Target"].values.astype(np.float32))

    # Peso de la clase positiva solo si el train sigue desbalanceado (mismo peso en train y val)
    pw = torch.tensor(n_neg / n_pos, device=DEVICE) if USAR_POS_WEIGHT else None

    # Modelo
    modelo = CNN5().to(DEVICE)
    print(f"Parametros: {sum(p.numel() for p in modelo.parameters()):,}")

    # Entrenamiento + validacion por epoca
    hist, mejor_ep = entrenar(modelo, Xtr, ytr, Xva, yva, pw)
    hist.to_csv(f"{CARPETA}/historial.csv", index=False)
    graficar_curvas(hist, mejor_ep, f"{CARPETA}/curvas_perdida.png")
    print(f"Mejor epoca segun validacion: {mejor_ep}")

    # Test con el MEJOR modelo
    modelo.load_state_dict(torch.load(f"{CARPETA}/model_best.pth", map_location=DEVICE, weights_only=True))
    _, p_val = evaluar(modelo, Xva, yva)
    _, p_test = evaluar(modelo, Xte, yte)
    y_val, y_test = yva.cpu().numpy().astype(int), yte.cpu().numpy().astype(int)

    # Umbral elegido en VALIDACION (indice de Youden), nunca en Test
    fpr, tpr, thr = roc_curve(y_val, p_val)
    umbral_val = float(thr[np.argmax(tpr - fpr)])

    # CSV de predicciones: mismo orden y mismos patientId que test.csv
    pred = pd.DataFrame({"patientId": df_te["patientId"].values, "y_true": y_test, "y_prob": p_test})
    assert list(pred.columns) == ["patientId", "y_true", "y_prob"]
    assert (pred["patientId"].values == df_te["patientId"].values).all()
    assert (pred["y_true"].values == df_te["Target"].values).all()
    pred.to_csv(f"{CARPETA}/test_predictions.csv", index=False)

    auc, pr_auc = roc_auc_score(y_test, p_test), average_precision_score(y_test, p_test)
    res = {"experimento": EXPERIMENTO, "n_train": int(len(y)), "n_sinteticas": n_gan, "mejor_epoca": int(mejor_ep),
           "auc_test": auc, "pr_auc_test": pr_auc,
           "test_umbral_0.5": metricas(y_test, p_test, 0.5),
           "test_umbral_val": metricas(y_test, p_test, umbral_val)}
    json.dump(res, open(f"{CARPETA}/metricas_test.json", "w"), indent=2)
    graficar_test(y_test, p_test, res["test_umbral_val"], auc, f"{CARPETA}/resultados_test.png")

    print("\n===== RESULTADOS EN TEST =====")
    print(f"AUC-ROC: {auc:.4f} | PR-AUC: {pr_auc:.4f}")
    for k in ["test_umbral_0.5", "test_umbral_val"]:
        m = res[k]
        print(f"{k}: umbral={m['umbral']} sens={m['sensibilidad']:.3f} esp={m['especificidad']:.3f} "
              f"prec={m['precision']:.3f} F1={m['f1']:.3f} acc={m['accuracy']:.3f}")
    print("\nArchivos guardados en", CARPETA)


if __name__ == "__main__":
    main()
