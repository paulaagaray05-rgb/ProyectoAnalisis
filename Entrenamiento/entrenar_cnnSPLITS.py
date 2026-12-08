
import os
import sys
import time
import json
import random
from multiprocessing import Pool
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    f1_score
)

# ===================================================
# CONFIGURACION
# ===================================================

SEED = 42
VERSION_SPLIT = "v1_sin_leakage"
sys.path.insert(
    0,
    "/kaggle/working/ProyectoAnalisis"
)

from normalizar_224 import leer_y_redimensionar_224

DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"

IMG_DIR = os.path.join(
    DATA_DIR,
    "stage_2_train_images"
)

SPLIT_DIR = "/kaggle/input/datasets/raulrebollogarcia/splits"

OUT_DIR = "/kaggle/working"

MAX_EPOCHS = 30
MAX_MINUTES = 10

BATCH_SIZE = 64
LR = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5

# ===================================================
# REPRODUCIBILIDAD
# ===================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True

# ===================================================
# CARGA DE DATOS
# ===================================================

def cargar(nombre):

    df = pd.read_csv(
    f"{SPLIT_DIR}/{nombre}_{VERSION_SPLIT}.csv"
)

    y = df["Target"].values.astype(np.int64)

    # Caché separada del experimento anterior
    ruta_x = (
    f"{OUT_DIR}/X_{nombre}_{VERSION_SPLIT}.npy"
)

    if os.path.exists(ruta_x):

        X = np.load(
            ruta_x,
            mmap_mode="r"
        )

    else:

        paths = [
            os.path.join(
                IMG_DIR,
                f"{pid}.dcm"
            )
            for pid in df["patientId"]
        ]

        t = time.time()

        with Pool(os.cpu_count()) as pool:

            X = np.stack(
                pool.map(
                    leer_y_redimensionar_224,
                    paths,
                    chunksize=64
                )
            )

        np.save(ruta_x, X)

        print(
            f"{nombre}: {len(X)} imágenes "
            f"leídas en {(time.time()-t)/60:.1f} min"
        )

    if len(X) != len(y):
        raise ValueError(
            f"Desajuste entre imágenes y etiquetas en {nombre}"
        )

    return X, y


print("Cargando conjuntos...")
for nombre in ["train", "val", "test"]:

    ruta = (
    f"{SPLIT_DIR}/"
    f"{nombre}_{VERSION_SPLIT}.csv"
)

    if not os.path.exists(ruta):

        raise FileNotFoundError(
            f"No existe: {ruta}"
        )

print(
    f"Usando split congelado: "
    f"{VERSION_SPLIT}"
)
Xtr_np, ytr_np = cargar("train")
Xva_np, yva_np = cargar("val")
Xte_np, yte_np = cargar("test")

# ===================================================
# DISPOSITIVO
# ===================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

usar_amp = device.type == "cuda"

print(
    "\nDispositivo:",
    device,
    torch.cuda.get_device_name(0)
    if usar_amp else ""
)

def a_tensor(X, y):

    return (
        torch.from_numpy(
            np.array(X, copy=True)
        ).unsqueeze(1).to(device),

        torch.from_numpy(y).float().to(device)
    )


Xtr, ytr = a_tensor(Xtr_np, ytr_np)
Xva, yva = a_tensor(Xva_np, yva_np)
Xte, yte = a_tensor(Xte_np, yte_np)

print(
    f"train {tuple(Xtr.shape)} | "
    f"val {tuple(Xva.shape)} | "
    f"test {tuple(Xte.shape)}"
)

# ===================================================
# DISTRIBUCION DE CLASES
# ===================================================

n_pos = int(ytr.sum().item())
n_neg = len(ytr) - n_pos

if n_pos == 0 or n_neg == 0:
    raise ValueError("Train debe contener ambas clases")

pos_weight = torch.tensor(
    [n_neg / n_pos],
    dtype=torch.float32,
    device=device
)

print("\nDistribución de entrenamiento:")
print("Sin neumonía:", n_neg)
print("Con neumonía:", n_pos)
print("Pos weight:", pos_weight.item())

# ===================================================
# LOTES
# ===================================================

def lotes(X, y, batch, barajar):

    idx = (
        torch.randperm(len(X), device=X.device)
        if barajar
        else torch.arange(len(X), device=X.device)
    )

    for i in range(0, len(X), batch):

        b = idx[i:i + batch]

        yield (
            X[b].float() / 255.0,
            y[b]
        )

# ===================================================
# ARQUITECTURA CNN
# ===================================================

def bloque(i, o):

    return nn.Sequential(
        nn.Conv2d(
            i, o,
            kernel_size=3,
            padding=1,
            bias=False
        ),

        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2)
    )


class CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            bloque(1, 16),
            bloque(16, 32),
            bloque(32, 64),
            bloque(64, 128)

        )

        self.head = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, 1)

        )

    def forward(self, x):

        return self.head(
            self.features(x)
        ).squeeze(1)


modelo = CNN().to(device)

print(
    "\nParámetros:",
    sum(p.numel() for p in modelo.parameters())
)

# ===================================================
# OPTIMIZACION
# ===================================================

crit = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

opt = torch.optim.AdamW(
    modelo.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt,
    mode="max",
    factor=0.5,
    patience=2,
    min_lr=1e-6
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=usar_amp
)

# ===================================================
# PREDICCIONES
# ===================================================

@torch.no_grad()
def predecir(X, y):

    modelo.eval()

    probs = []

    for xb, _ in lotes(
        X, y, 256, False
    ):

        with torch.autocast(
            device_type=device.type,
            enabled=usar_amp
        ):

            salida = modelo(xb)

        probs.append(
            torch.sigmoid(salida)
            .float()
            .cpu()
        )

    return torch.cat(probs).numpy()


# ===================================================
# ENTRENAMIENTO
# ===================================================

t0 = time.time()

mejor_auc = -1.0
sin_mejora = 0

hist = []

ruta_modelo = (
    f"{OUT_DIR}/"
    f"cnn_best_ponderada_{VERSION_SPLIT}.pt"
)

for epoca in range(1, MAX_EPOCHS + 1):

    modelo.train()

    perdida = torch.zeros(
        (),
        device=device
    )

    for xb, yb in lotes(
        Xtr,
        ytr,
        BATCH_SIZE,
        True
    ):

        opt.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type=device.type,
            enabled=usar_amp
        ):

            salida = modelo(xb)

            loss = crit(
                salida,
                yb
            )

        scaler.scale(loss).backward()

        scaler.step(opt)
        scaler.update()

        perdida += loss.detach() * len(xb)

    perdida = (
        perdida.item() / len(Xtr)
    )

    # VALIDACION
    p_val = predecir(
        Xva,
        yva
    )

    auc_val = roc_auc_score(
        yva.cpu().numpy(),
        p_val
    )

    scheduler.step(auc_val)

    lr_actual = opt.param_groups[0]["lr"]

    minutos = (
        time.time() - t0
    ) / 60

    hist.append({

        "epoca": epoca,
        "loss_train": perdida,
        "auc_val": auc_val,
        "lr": lr_actual

    })

    print(
        f"Época {epoca:2d} | "
        f"loss {perdida:.4f} | "
        f"AUC val {auc_val:.4f} | "
        f"LR {lr_actual:.6f} | "
        f"{minutos:.1f} min",
        flush=True
    )

    if auc_val > mejor_auc:

        mejor_auc = auc_val
        sin_mejora = 0

        torch.save(
            modelo.state_dict(),
            ruta_modelo
        )

    else:

        sin_mejora += 1

    if sin_mejora >= PATIENCE:

        print(
            "Early stopping: el AUC de validación no mejora."
        )

        break

    if minutos >= MAX_MINUTES:

        print(
            f"Tope de {MAX_MINUTES} minutos alcanzado."
        )

        break


# ===================================================
# EVALUACION FINAL
# ===================================================

if not os.path.exists(ruta_modelo):

    raise RuntimeError(
        "No se ha guardado ningún modelo."
    )

modelo.load_state_dict(
    torch.load(
        ruta_modelo,
        map_location=device,
        weights_only=True
    )
)

yv = yva.cpu().numpy()
yt = yte.cpu().numpy()

p_val = predecir(Xva, yva)
p_test = predecir(Xte, yte)

# Umbral seleccionado exclusivamente en validación
fpr_val, tpr_val, thr_val = roc_curve(
    yv,
    p_val
)

umbral_val = float(
    thr_val[
        np.argmax(tpr_val - fpr_val)
    ]
)

# ===================================================
# METRICAS
# ===================================================

def metricas(y, p, umbral):

    pred = (
        p >= umbral
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    return {

        "umbral": round(float(umbral), 4),

        "sensibilidad": (
            tp / (tp + fn)
            if tp + fn else 0
        ),

        "especificidad": (
            tn / (tn + fp)
            if tn + fp else 0
        ),

        "precision": (
            tp / (tp + fp)
            if tp + fp else 0
        ),

        "f1": f1_score(
            y,
            pred,
            zero_division=0
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)

    }


auc_test = roc_auc_score(
    yt,
    p_test
)

res = {
    "split": VERSION_SPLIT,

    "experimento": "todos_los_datos_ponderados",

    "auc_val": float(mejor_auc),

    "auc_test": float(auc_test),

    "pos_weight": float(pos_weight.item()),

    "test_umbral_0.5": metricas(
        yt,
        p_test,
        0.5
    ),

    "test_umbral_val": metricas(
        yt,
        p_test,
        umbral_val
    ),

    "minutos_entrenamiento": (
        time.time() - t0
    ) / 60

}

print("\n===== RESULTADOS EN TEST =====")

print(
    f"AUC-ROC: {auc_test:.4f}"
)

for k in [
    "test_umbral_0.5",
    "test_umbral_val"
]:

    m = res[k]

    print(
        f"{k}: "
        f"umbral={m['umbral']} "
        f"sens={m['sensibilidad']:.3f} "
        f"esp={m['especificidad']:.3f} "
        f"prec={m['precision']:.3f} "
        f"F1={m['f1']:.3f}"
    )

# ===================================================
# GUARDAR RESULTADOS
# ===================================================

json.dump(

    {
        "historial": hist,
        **res
    },

    open(
        f"{OUT_DIR}/cnn_resultados_ponderada_{VERSION_SPLIT}.json",
        "w"
    ),

    indent=2

)

# ===================================================
# GRAFICAS
# ===================================================

m = res["test_umbral_val"]

fig, ax = plt.subplots(
    1, 3,
    figsize=(16, 4.5)
)

# CURVAS
ax[0].plot(
    [h["epoca"] for h in hist],
    [h["loss_train"] for h in hist],
    "o-",
    color="crimson"
)

ax[0].set_xlabel("Época")
ax[0].set_ylabel("Loss train", color="crimson")

ax2 = ax[0].twinx()

ax2.plot(
    [h["epoca"] for h in hist],
    [h["auc_val"] for h in hist],
    "s-",
    color="steelblue"
)

ax2.set_ylabel("AUC validación")
ax[0].set_title("Curvas de entrenamiento")

# ROC
f, t, _ = roc_curve(
    yt,
    p_test
)

ax[1].plot(
    f,
    t,
    color="darkorange",
    label=f"AUC = {auc_test:.3f}"
)

ax[1].plot(
    [0, 1],
    [0, 1],
    "k--"
)

ax[1].set_xlabel("1 - Especificidad")
ax[1].set_ylabel("Sensibilidad")
ax[1].set_title("Curva ROC test")
ax[1].legend()

# MATRIZ DE CONFUSION
cm = np.array([

    [m["tn"], m["fp"]],
    [m["fn"], m["tp"]]

])

ax[2].imshow(
    cm,
    cmap="Blues"
)

for (i, j), v in np.ndenumerate(cm):

    ax[2].text(
        j,
        i,
        v,
        ha="center",
        va="center",
        fontsize=13
    )

ax[2].set_xticks([0, 1])
ax[2].set_xticklabels([
    "No neumonía",
    "Neumonía"
])

ax[2].set_yticks([0, 1])
ax[2].set_yticklabels([
    "No neumonía",
    "Neumonía"
])

ax[2].set_xlabel("Predicción")
ax[2].set_ylabel("Real")

ax[2].set_title(
    f"Matriz de confusión "
    f"(umbral {m['umbral']})"
)

plt.tight_layout()

plt.savefig(
    f"{OUT_DIR}/cnn_resultados_ponderada_{VERSION_SPLIT}.png",
    dpi=150
)

plt.close(fig)

print(
    f"\nFigura guardada: cnn_resultados_ponderada_{VERSION_SPLIT}.png"
)

print(
    f"Modelo guardado: "
    f"cnn_best_ponderada_{VERSION_SPLIT}.pt"
)


# ============================================================
# AUDITORIA DE SESGO AP/PA Y APRENDIZAJE DE NEUMONIA
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    accuracy_score
)

print("\n")
print("=" * 65)
print("AUDITORIA DEL MODELO: NEUMONIA VS VIEWPOSITION")
print("=" * 65)

# ------------------------------------------------------------
# 1. RECUPERAR LOS CSV EN EL MISMO ORDEN DE LAS PREDICCIONES
# ------------------------------------------------------------

df_train = pd.read_csv(
    f"{SPLIT_DIR}/train_{VERSION_SPLIT}.csv"
)

df_test = pd.read_csv(
    f"{SPLIT_DIR}/test_{VERSION_SPLIT}.csv"
)

assert len(df_test) == len(p_test)
assert np.array_equal(
    df_test["Target"].values,
    yte_np
), "Las etiquetas y las imágenes no están en el mismo orden"

# Comprobar posiciones
print("\nDistribución de posiciones en TEST:")
print(df_test["ViewPosition"].value_counts(dropna=False))

# ------------------------------------------------------------
# 2. AUC Y METRICAS SEPARADAS AP / PA
# ------------------------------------------------------------

print("\n" + "=" * 50)
print("PRUEBA 1: RENDIMIENTO DE LA CNN POR POSICION")
print("=" * 50)

resultados_posicion = []

for posicion in ["AP", "PA"]:

    mascara = (
        df_test["ViewPosition"].values == posicion
    )

    y_real = yte_np[mascara]
    probabilidades = p_test[mascara]

    if len(y_real) == 0:
        print(f"\n{posicion}: no hay imágenes")
        continue

    print(f"\nPOSICION {posicion}")
    print("Imágenes:", len(y_real))
    print("Neumonía:", int(y_real.sum()))
    print("Sin neumonía:", int((y_real == 0).sum()))

    if len(np.unique(y_real)) < 2:
        print("No se puede calcular AUC: falta una clase")
        continue

    auc = roc_auc_score(
        y_real,
        probabilidades
    )

    predicciones = (
        probabilidades >= umbral_val
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_real,
        predicciones,
        labels=[0, 1]
    ).ravel()

    sensibilidad = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    especificidad = (
        tn / (tn + fp)
        if tn + fp else 0
    )

    resultados_posicion.append({
        "posicion": posicion,
        "n": len(y_real),
        "AUC": auc,
        "sensibilidad": sensibilidad,
        "especificidad": especificidad
    })

    print(f"AUC-ROC: {auc:.4f}")
    print(f"Sensibilidad: {sensibilidad:.4f}")
    print(f"Especificidad: {especificidad:.4f}")

# ------------------------------------------------------------
# 3. MODELO DE CONTROL: SOLO VIEWPOSITION
# ------------------------------------------------------------

print("\n" + "=" * 50)
print("PRUEBA 2: MODELO QUE SOLO CONOCE AP / PA")
print("=" * 50)

# Una variable categórica, sin información de píxeles
X_control_train = pd.get_dummies(
    df_train["ViewPosition"].fillna("DESCONOCIDA"),
    dtype=int
)

X_control_test = pd.get_dummies(
    df_test["ViewPosition"].fillna("DESCONOCIDA"),
    dtype=int
)

X_control_test = X_control_test.reindex(
    columns=X_control_train.columns,
    fill_value=0
)

y_control_train = df_train["Target"].values
y_control_test = df_test["Target"].values

control = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

control.fit(
    X_control_train,
    y_control_train
)

p_control = control.predict_proba(
    X_control_test
)[:, 1]

auc_control = roc_auc_score(
    y_control_test,
    p_control
)

pred_control = (
    p_control >= 0.5
).astype(int)

bal_acc_control = balanced_accuracy_score(
    y_control_test,
    pred_control
)

print(f"AUC solo AP/PA: {auc_control:.4f}")
print(
    f"Balanced accuracy: {bal_acc_control:.4f}"
)

print("\nProbabilidad media de neumonía por posición:")

for posicion in df_test["ViewPosition"].unique():

    mascara = (
        df_test["ViewPosition"].values == posicion
    )

    print(
        posicion,
        ":",
        round(float(p_control[mascara].mean()), 4)
    )

# ------------------------------------------------------------
# 4. COMPARAR PROBABILIDADES DE LA CNN
# ------------------------------------------------------------

print("\n" + "=" * 50)
print("PRUEBA 3: DISTRIBUCION DE PREDICCIONES")
print("=" * 50)

df_auditoria = df_test[
    ["ViewPosition", "Target"]
].copy()

df_auditoria["prob_CNN"] = p_test

tabla = df_auditoria.pivot_table(
    index="ViewPosition",
    columns="Target",
    values="prob_CNN",
    aggfunc=["mean", "median", "count"]
)

print("\nProbabilidades de la CNN:")
print(tabla)

print("\nInterpretación de las columnas:")
print("Target 0 = Sin neumonía")
print("Target 1 = Con neumonía")

# ------------------------------------------------------------
# 5. GUARDAR INFORME
# ------------------------------------------------------------

resultados_df = pd.DataFrame(
    resultados_posicion
)

resultados_df.to_csv(
    f"{OUT_DIR}/auditoria_AP_PA_{VERSION_SPLIT}.csv",
    index=False
)

df_auditoria.to_csv(
    f"{OUT_DIR}/predicciones_auditoria_{VERSION_SPLIT}.csv",
    index=False
)

resumen_auditoria = {
    "auc_CNN_global": float(
        roc_auc_score(yte_np, p_test)
    ),
    "auc_solo_ViewPosition": float(auc_control),
    "balanced_accuracy_ViewPosition": float(
        bal_acc_control
    ),
    "umbral_CNN": float(umbral_val)
}

with open(
    f"{OUT_DIR}/resumen_auditoria_{VERSION_SPLIT}.json",
    "w"
) as f:
    json.dump(
        resumen_auditoria,
        f,
        indent=2
    )

print("\n" + "=" * 65)
print("AUDITORIA TERMINADA")
print("=" * 65)

print("Archivos generados:")
print(
    f"- auditoria_AP_PA_{VERSION_SPLIT}.csv"
)

print(
    f"- predicciones_auditoria_{VERSION_SPLIT}.csv"
)

print(
    f"- resumen_auditoria_{VERSION_SPLIT}.json"
)

# ============================================================
# GRAD-CAM PARA TU CNN
# ============================================================


# Última capa convolucional
target_layer = modelo.features[-1][0]

activaciones = {}

def guardar_activaciones(module, inputs, output):

    activaciones["features"] = output
    output.retain_grad()


handle = target_layer.register_forward_hook(
    guardar_activaciones
)


def calcular_gradcam(indice):

    modelo.eval()
    modelo.zero_grad(set_to_none=True)

    # La misma normalización utilizada durante entrenamiento
    x = Xte[indice:indice+1].float() / 255.0

    # Forward
    logit = modelo(x)

    # Backward sobre la salida de neumonía
    logit.backward()

    features = activaciones["features"]
    gradients = features.grad

    # Pesos de importancia por canal
    pesos = gradients.mean(
        dim=(2, 3),
        keepdim=True
    )

    # Combinación ponderada de mapas
    cam = torch.relu(
        (pesos * features).sum(dim=1, keepdim=True)
    )

    # Redimensionar a 224 x 224
    cam = F.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0].detach().cpu().numpy()

    # Normalizar
    cam = cam - cam.min()

    if cam.max() > 0:
        cam = cam / cam.max()

    imagen = (
        x[0, 0]
        .detach()
        .cpu()
        .numpy()
    )

    probabilidad = torch.sigmoid(
        logit
    ).item()

    return imagen, cam, probabilidad


# ============================================================
# SELECCIONAR EJEMPLOS AP / PA Y TARGET
# ============================================================

seleccionados = []

for posicion in ["AP", "PA"]:

    for clase in [0, 1]:

        candidatos = np.where(
            (df_test["ViewPosition"].values == posicion)
            &
            (df_test["Target"].values == clase)
        )[0]

        if len(candidatos) > 0:
            seleccionados.append(
                int(candidatos[0])
            )

print("Radiografías seleccionadas:", seleccionados)


# ============================================================
# MOSTRAR RESULTADOS
# ============================================================

fig, axes = plt.subplots(
    len(seleccionados),
    3,
    figsize=(13, 4 * len(seleccionados))
)

if len(seleccionados) == 1:
    axes = np.expand_dims(axes, axis=0)

for fila, indice in enumerate(seleccionados):

    imagen, cam, prob = calcular_gradcam(indice)

    posicion = df_test.iloc[indice]["ViewPosition"]
    clase = int(yte_np[indice])

    axes[fila, 0].imshow(
        imagen,
        cmap="gray"
    )

    axes[fila, 0].set_title(
        f"Original | {posicion} | "
        f"Real: {'Neumonía' if clase else 'Normal'}"
    )

    axes[fila, 1].imshow(
        cam,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[fila, 1].set_title(
        "Mapa Grad-CAM"
    )

    axes[fila, 2].imshow(
        imagen,
        cmap="gray"
    )

    axes[fila, 2].imshow(
        cam,
        cmap="jet",
        alpha=0.40,
        vmin=0,
        vmax=1
    )

    axes[fila, 2].set_title(
        f"Superposición | P(neumonía)={prob:.3f}"
    )

    for ax in axes[fila]:
        ax.axis("off")

plt.tight_layout()

plt.savefig(
    f"{OUT_DIR}/gradcam_auditoria_{VERSION_SPLIT}.png",
    dpi=180,
    bbox_inches="tight"
)

plt.show()

handle.remove()

print(
    "Grad-CAM guardado en:",
    f"{OUT_DIR}/gradcam_auditoria_{VERSION_SPLIT}.png"
)
