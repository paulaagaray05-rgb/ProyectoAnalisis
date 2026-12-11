%%writefile /kaggle/working/ProyectoAnalisis/gradcam_cnns.py
"""
gradcam_cnns.py  -  Grad-CAM de la CNN propia (5 capas) y de ResNeXt-50 sobre los MISMOS casos de Test.

Uso en Kaggle:
    !python -u ProyectoAnalisis/gradcam_cnns.py
    !python -u ProyectoAnalisis/gradcam_cnns.py --variante con_gan --n_por_categoria 3

Entradas:
    test.csv, X_test_clahe.npy                    Test (imagenes uint8 224x224 con CLAHE, mismo orden que el CSV)
    cnn_<variante>/model_best.pth                 checkpoint de la CNN propia (script cnn_sin_gan.py / cnn_con_gan.py)
    resnext_<variante>_best.pt                    checkpoint de ResNeXt-50 (script entrenar_resnext.py)
    Si los checkpoints estan en otra carpeta (p. ej. un Kaggle Dataset compartido), usa --ckpt_cnn / --ckpt_resnext
    y --modelos_dir / --datos_dir.

Salidas en /kaggle/working/gradcam/:
    casos_gradcam.csv                  LISTA FIJA de casos (patientId, y_true, categoria TP/TN/FP/FN). Persona 3 debe
                                       leer este mismo CSV para aplicar Grad-CAM a Swin V2 sobre los mismos pacientes.
    gradcam_<categoria>_<patientId>.png  figura por caso: imagen | Grad-CAM CNN propia | Grad-CAM ResNeXt-50
    gradcam_resumen.png                todos los casos en una sola figura
    resultados_casos.csv               probabilidades y aciertos de cada modelo en esos casos

Como se eligen los casos: se clasifica TODO Test con un modelo de referencia (por defecto ResNeXt-50, con su umbral
elegido en validacion) y, con SEED = 42, se muestrean N casos de cada tipo (TP, FN, FP, TN). La lista se guarda y,
mientras exista casos_gradcam.csv, se REUTILIZA (aunque cambies de modelo), para que todo el equipo use los mismos
pacientes. Con --regenerar_casos se vuelve a elegir.

Nota sobre la interpretacion: con una salida binaria, Grad-CAM se calcula respecto al logit de "neumonia". Las zonas
calientes son las que empujan la prediccion HACIA neumonia; en un caso sano (TN) el mapa muestra que zonas, si
alguna, le parecen sospechosas a la red.
"""
import os
import json
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")                      # sin pantalla: las figuras se guardan en PNG
import matplotlib.pyplot as plt
from torchvision import models

# ======================= CONFIGURACION =======================
SEED = 42
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CATEGORIAS = ["TP", "FN", "FP", "TN"]      # orden en que se muestran los casos
NOMBRE = {"cnn": "CNN propia", "resnext": "ResNeXt-50"}
# =============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ===================== 1. ARQUITECTURAS (iguales a las del entrenamiento) =====================
class CNN5(nn.Module):
    """CNN propia de 5 capas convolucionales. Misma definicion que en cnn_sin_gan.py / cnn_con_gan.py
    (los nombres de las capas deben coincidir para poder cargar el checkpoint)."""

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

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)      # (B,) logits


def crear_resnext():
    """ResNeXt-50 (32x4d) con la misma cabeza que en entrenar_resnext.py. weights=None: no hace falta
    descargar nada porque los pesos vienen del checkpoint."""
    m = models.resnext50_32x4d(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
    return m


# ===================== 2. PREPROCESADO DE CADA MODELO =====================
def preparar_cnn(xb):
    """uint8 (B,H,W) -> float (B,1,H,W) en [0, 1], 1 canal (como en el entrenamiento de la CNN propia)."""
    return xb.float().div(255.0).unsqueeze(1)


def preparar_resnext(xb):
    """uint8 (B,H,W) -> float (B,3,H,W): [0,1], 3 canales y normalizacion de ImageNet."""
    x = xb.float().div(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
    return (x - MEAN) / STD


# ===================== 3. CARGA DE MODELOS Y UMBRALES =====================
def leer_umbral(nombre, variante, modelos_dir):
    """Umbral elegido en VALIDACION durante el entrenamiento (nunca en Test). Si no se encuentra, 0.5."""
    ruta = ""
    try:
        if nombre == "cnn":
            ruta = f"{modelos_dir}/cnn_{variante}/metricas_test.json"
            return float(json.load(open(ruta))["test_umbral_val"]["umbral"])
        ruta = f"{modelos_dir}/resnext_{variante}_historial.json"
        return float(json.load(open(ruta))["test"]["umbral_val"]["umbral"])
    except (FileNotFoundError, KeyError):
        print(f"AVISO: no se encontro el umbral de validacion de {NOMBRE[nombre]} ({ruta}); se usa 0.5")
        return 0.5


def capa_objetivo_cnn(modelo):
    """Ultima capa convolucional de la CNN propia: se toma la salida de su ReLU (conv -> BN -> ReLU),
    antes del ultimo MaxPool, con mapas de 14x14."""
    idx_conv = [i for i, m in enumerate(modelo.features) if isinstance(m, nn.Conv2d)][-1]
    capa = modelo.features[idx_conv + 2]
    assert isinstance(capa, nn.ReLU), "Estructura inesperada de CNN5"
    return capa


def cargar_modelos(args):
    """Devuelve {'cnn': {...}, 'resnext': {...}} con modelo, funcion de preparacion, capa objetivo y umbral."""
    v, md = args.variante, args.modelos_dir
    rutas = {"cnn": args.ckpt_cnn or f"{md}/cnn_{v}/model_best.pth",
             "resnext": args.ckpt_resnext or f"{md}/resnext_{v}_best.pt"}
    faltan = [r for r in rutas.values() if not os.path.exists(r)]
    if faltan:
        raise SystemExit("Faltan checkpoints:\n  " + "\n  ".join(faltan) +
                         "\nUsa --ckpt_cnn / --ckpt_resnext para indicar otra ruta.")

    cnn, rx = CNN5().to(DEVICE), crear_resnext().to(DEVICE)
    for modelo, ruta in [(cnn, rutas["cnn"]), (rx, rutas["resnext"])]:
        modelo.load_state_dict(torch.load(ruta, map_location=DEVICE, weights_only=True))
        modelo.eval()                                         # BatchNorm y Dropout en modo evaluacion

    umbrales = {"cnn": args.umbral_cnn if args.umbral_cnn is not None else leer_umbral("cnn", v, md),
                "resnext": args.umbral_resnext if args.umbral_resnext is not None else leer_umbral("resnext", v, md)}
    return {"cnn": {"modelo": cnn, "preparar": preparar_cnn, "capa": capa_objetivo_cnn(cnn),
                    "umbral": umbrales["cnn"]},
            "resnext": {"modelo": rx, "preparar": preparar_resnext, "capa": rx.layer4[-1],
                        "umbral": umbrales["resnext"]}}


# ===================== 4. SELECCION DE CASOS DE TEST =====================
@torch.no_grad()
def predecir(modelo, preparar, X, lote=64):
    """Probabilidad de neumonia para todo Test (en float32, sin autocast, para que coincida con Grad-CAM)."""
    modelo.eval()
    salida = []
    for i in range(0, len(X), lote):
        xb = torch.from_numpy(np.array(X[i:i + lote])).to(DEVICE)          # copia: el memmap es de solo lectura
        salida.append(torch.sigmoid(modelo(preparar(xb)).reshape(len(xb), -1)[:, 0]).cpu())
    return torch.cat(salida).numpy()


def categorizar(y, p, umbral):
    pred = p >= umbral
    return np.where((y == 1) & pred, "TP", np.where((y == 0) & ~pred, "TN", np.where((y == 0) & pred, "FP", "FN")))


def seleccionar_casos(df_te, X, modelos, args):
    """Clasifica Test con el modelo de referencia y muestrea (SEED = 42) N casos de cada categoria."""
    ref = modelos[args.referencia]
    print(f"Clasificando Test con el modelo de referencia ({NOMBRE[args.referencia]}, umbral {ref['umbral']:.3f})...")
    p_ref = predecir(ref["modelo"], ref["preparar"], X)
    y = df_te["Target"].values.astype(int)
    cats = categorizar(y, p_ref, ref["umbral"])
    print("Categorias en Test:", {c: int((cats == c).sum()) for c in CATEGORIAS})

    rng = np.random.default_rng(SEED)
    filas = []
    for c in CATEGORIAS:
        candidatos = np.flatnonzero(cats == c)
        if len(candidatos) < args.n_por_categoria:
            print(f"AVISO: solo hay {len(candidatos)} casos {c}; se usan todos.")
        for i in np.sort(rng.choice(candidatos, size=min(args.n_por_categoria, len(candidatos)), replace=False)):
            filas.append({"patientId": df_te["patientId"].iloc[i], "y_true": int(y[i]), "categoria": c,
                          "idx_test": int(i), "p_ref": float(p_ref[i]), "modelo_referencia": args.referencia})
    return pd.DataFrame(filas)


def cargar_o_crear_casos(df_te, X, modelos, args):
    """Reutiliza casos_gradcam.csv si existe (para que todo el equipo use los mismos pacientes)."""
    ruta = f"{args.out_dir}/casos_gradcam.csv"
    if os.path.exists(ruta) and not args.regenerar_casos:
        casos = pd.read_csv(ruta)
        posicion = pd.Series(np.arange(len(df_te)), index=df_te["patientId"])
        faltan = set(casos["patientId"]) - set(posicion.index)
        assert not faltan, f"Pacientes de {ruta} que no estan en test.csv: {faltan}"
        casos["idx_test"] = posicion.loc[casos["patientId"]].values          # por si cambio el orden
        casos["y_true"] = df_te["Target"].values[casos["idx_test"].values].astype(int)
        print(f"Se reutilizan los {len(casos)} casos de {ruta}")
    else:
        casos = seleccionar_casos(df_te, X, modelos, args)
        casos.to_csv(ruta, index=False)
        print(f"Se guardaron {len(casos)} casos nuevos en {ruta}  (comparte este CSV con Persona 3)")
    return casos


# ===================== 5. GRAD-CAM =====================
def calcular_gradcam(modelo, capa, x):
    """
    Grad-CAM de un unico ejemplo x (1,C,H,W) respecto al logit de 'neumonia'.
      1) Se guardan las activaciones A de la capa objetivo y el gradiente dY/dA.
      2) Peso de cada canal = media espacial del gradiente.
      3) CAM = ReLU( sum_canales peso * A ), reescalado a 224x224 y normalizado a [0, 1].
    Devuelve (cam (224,224) en [0,1], probabilidad de neumonia).
    """
    guardado = {}

    def hook_forward(modulo, entrada, salida):
        guardado["act"] = salida
        salida.register_hook(lambda g: guardado.__setitem__("grad", g))   # gradiente respecto a la salida

    h = capa.register_forward_hook(hook_forward)
    try:
        modelo.eval()
        modelo.zero_grad(set_to_none=True)
        logit = modelo(x).reshape(-1)[0]
        logit.backward()
    finally:
        h.remove()

    act, grad = guardado["act"].detach(), guardado["grad"]
    pesos = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((pesos * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else torch.zeros_like(cam)
    return cam.cpu().numpy(), float(torch.sigmoid(logit.detach()))


# ===================== 6. FIGURAS =====================
def dibujar(ax, img, cam=None, titulo="", color="black"):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if cam is not None:
        ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)          # mapa de calor superpuesto
    ax.set_title(titulo, fontsize=9, color=color)
    ax.axis("off")


def titulo_modelo(nombre, p, umbral, y):
    pred = int(p >= umbral)
    acierto = pred == y
    txt = f"{NOMBRE[nombre]}\nP(neumonia) = {p:.2f}  ->  {'Neumonia' if pred else 'Sano'}  ({'OK' if acierto else 'ERROR'})"
    return txt, ("darkgreen" if acierto else "crimson")


def dibujar_caso(axes, img, fila, res, modelos):
    etiqueta = "Neumonia" if fila["y_true"] == 1 else "Sano"
    dibujar(axes[0], img, None, f"{fila['patientId'][:13]}...\nReal: {etiqueta}  |  caso {fila['categoria']}")
    for ax, nombre in zip(axes[1:], ["cnn", "resnext"]):
        txt, color = titulo_modelo(nombre, res[nombre]["p"], modelos[nombre]["umbral"], fila["y_true"])
        dibujar(ax, img, res[nombre]["cam"], txt, color)


# ===================== MAIN =====================
def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM de la CNN propia y ResNeXt-50 sobre casos fijos de Test")
    p.add_argument("--variante", choices=["sin_gan", "con_gan"], default="sin_gan",
                   help="que checkpoints cargar (se usa la misma variante en los dos modelos)")
    p.add_argument("--datos_dir", default="/kaggle/working", help="carpeta con test.csv y X_test_clahe.npy")
    p.add_argument("--modelos_dir", default="/kaggle/working", help="carpeta con los checkpoints y sus JSON")
    p.add_argument("--out_dir", default="/kaggle/working/gradcam")
    p.add_argument("--ckpt_cnn", default=None, help="ruta del .pth de la CNN propia (si no es la habitual)")
    p.add_argument("--ckpt_resnext", default=None, help="ruta del .pt de ResNeXt-50 (si no es la habitual)")
    p.add_argument("--umbral_cnn", type=float, default=None, help="umbral (de validacion) de la CNN propia")
    p.add_argument("--umbral_resnext", type=float, default=None, help="umbral (de validacion) de ResNeXt-50")
    p.add_argument("--referencia", choices=["resnext", "cnn"], default="resnext",
                   help="modelo que clasifica Test para elegir TP/TN/FP/FN")
    p.add_argument("--n_por_categoria", type=int, default=2)
    p.add_argument("--regenerar_casos", action="store_true", help="elegir de nuevo los casos aunque exista el CSV")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed()
    os.makedirs(args.out_dir, exist_ok=True)
    print("Dispositivo:", DEVICE)

    # Test (siempre reales)
    df_te = pd.read_csv(f"{args.datos_dir}/test.csv")
    X = np.load(f"{args.datos_dir}/X_test_clahe.npy", mmap_mode="r")
    assert len(X) == len(df_te), "X_test_clahe.npy no coincide con test.csv"

    modelos = cargar_modelos(args)
    casos = cargar_o_crear_casos(df_te, X, modelos, args)

    # Grad-CAM de cada caso con cada modelo
    resultados, todos = [], []
    for _, fila in casos.iterrows():
        idx = int(fila["idx_test"])
        img = np.array(X[idx])                                              # copia en memoria (224x224 uint8)
        xb = torch.from_numpy(img[None]).to(DEVICE)                     # (1,H,W) uint8
        res = {}
        for nombre, m in modelos.items():
            cam, p = calcular_gradcam(m["modelo"], m["capa"], m["preparar"](xb))
            res[nombre] = {"cam": cam, "p": p}

        # Figura individual: imagen | CNN propia | ResNeXt-50
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
        dibujar_caso(axes, img, fila, res, modelos)
        fig.colorbar(plt.cm.ScalarMappable(cmap="jet"), ax=axes, fraction=0.015, pad=0.02,
                     label="Importancia Grad-CAM (0-1)")
        fig.savefig(f"{args.out_dir}/gradcam_{fila['categoria']}_{fila['patientId'][:8]}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        todos.append((img, fila, res))
        resultados.append({"patientId": fila["patientId"], "categoria_ref": fila["categoria"], "y_true": fila["y_true"],
                           "p_cnn": res["cnn"]["p"], "pred_cnn": int(res["cnn"]["p"] >= modelos["cnn"]["umbral"]),
                           "p_resnext": res["resnext"]["p"],
                           "pred_resnext": int(res["resnext"]["p"] >= modelos["resnext"]["umbral"])})

    # Figura resumen con todos los casos
    n = len(todos)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.7 * n))
    axes = np.atleast_2d(axes)
    for fila_ax, (img, fila, res) in zip(axes, todos):
        dibujar_caso(fila_ax, img, fila, res, modelos)
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/gradcam_resumen.png", dpi=90)
    plt.close(fig)

    pd.DataFrame(resultados).to_csv(f"{args.out_dir}/resultados_casos.csv", index=False)
    print(pd.DataFrame(resultados).round(3).to_string(index=False))
    print(f"\nFiguras y CSV guardados en {args.out_dir}")


if __name__ == "__main__":
    main()