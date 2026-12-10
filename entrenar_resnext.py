"""
entrenar_resnext.py  -  Fine-tuning completo de ResNeXt-50 (32x4d) para detectar neumonia en RSNA.

Uso en Kaggle (el notebook solo necesita una linea):
    !python -u ProyectoAnalisis/entrenar_resnext.py                      # entrena sin_gan y con_gan
    !python -u ProyectoAnalisis/entrenar_resnext.py --variante sin_gan   # solo una variante

Entradas (generadas por dividir_datos.py y por el script de CLAHE + GAN, en /kaggle/working/):
    val.csv, test.csv                      pacientes de Val y Test (siempre reales)
    X_val_clahe.npy, X_test_clahe.npy      imagenes uint8 (N, 224, 224) con CLAHE, mismo orden que su CSV
    X_train_clahe.npy + train_completo.csv imagenes reales de Train (mismo orden que train_completo.csv)
    train.csv                              Train balanceado por undersampling   -> variante sin_gan
    train_gan.csv + X_synth.npy            Train + sinteticas de la GAN         -> variante con_gan

Salidas en /kaggle/working/ (una por variante, prefijo resnext_<variante>_):
    _best.pt                  mejor checkpoint segun el AUC de validacion
    _test_preds.npz           y_true e y_prob en Test (para la evaluacion comparativa global)
    _test_predictions.csv     lo mismo con patientId (formato del equipo: patientId,y_true,y_prob)
    _historial.json           metricas por epoca, configuracion y metricas finales en Test
    _curvas.png               perdida (train/val) y AUC de validacion
"""
import os
import json
import time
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
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix

# ======================= CONFIGURACION =======================
SEED = 42
OUT_DIR = "/kaggle/working"
IMG_SIZE = 224

# Variante "sin_gan":
#   "undersampling" -> train.csv (clases balanceadas quitando negativas)
#   "completo"      -> todas las originales de train_completo.csv + pos_weight en la perdida
MODO_SIN_GAN = "undersampling"

EPOCAS = 20
PACIENCIA = 4            # epocas sin mejorar el AUC de validacion antes de parar (early stopping)
MAX_MINUTOS = 40         # tope de tiempo de entrenamiento POR variante
BATCH = 32
LR = 1e-4                # learning rate bajo: fine-tuning de una red preentrenada
WEIGHT_DECAY = 1e-4
P_DROPOUT = 0.3          # dropout antes de la capa final
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# =============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"            # entrenamiento mixto (autocast + GradScaler) solo con GPU
torch.backends.cudnn.benchmark = True
MEAN = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)


def set_seed(seed=SEED):
    """Fija todas las semillas para que el entrenamiento sea reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ===================== 1. ARCHIVOS Y DATOS =====================
def ruta(nombre):
    return f"{OUT_DIR}/{nombre}"


def archivos_necesarios(variante, modo_sin_gan):
    """Lista de archivos que hacen falta para entrenar una variante."""
    comunes = ["val.csv", "test.csv", "X_val_clahe.npy", "X_test_clahe.npy", "X_train_clahe.npy"]
    if variante == "sin_gan":
        extra = ["train_completo.csv"] + (["train.csv"] if modo_sin_gan == "undersampling" else [])
    else:
        extra = ["train_gan.csv", "X_synth.npy"]    # los genera Persona 1 con el script de la GAN
    return [ruta(f) for f in comunes + extra]


def cargar_val_test():
    """Val y Test: SIEMPRE imagenes reales, tal cual salen de val.csv / test.csv (nunca sinteticas)."""
    df_va, df_te = pd.read_csv(ruta("val.csv")), pd.read_csv(ruta("test.csv"))
    X_va, X_te = np.load(ruta("X_val_clahe.npy")), np.load(ruta("X_test_clahe.npy"))
    assert len(X_va) == len(df_va) and len(X_te) == len(df_te), "X_*.npy no coincide con su CSV"
    return df_va, X_va, df_te, X_te


def verificar_sin_fuga(tabla, df_va, df_te):
    """Comprobaciones anti-fuga: sin pacientes compartidos y sin sinteticas fuera de Train."""
    orig, sint = tabla[tabla["origen"] == "original"], tabla[tabla["origen"] == "gan"]
    assert len(orig) + len(sint) == len(tabla), "Valores de 'origen' inesperados"
    assert not orig["patientId"].duplicated().any(), "Pacientes repetidos en Train"
    assert set(orig["patientId"]).isdisjoint(df_va["patientId"]), "FUGA: paciente de Train en Val"
    assert set(orig["patientId"]).isdisjoint(df_te["patientId"]), "FUGA: paciente de Train en Test"
    assert set(df_va["patientId"]).isdisjoint(df_te["patientId"]), "FUGA: paciente en Val y Test"
    assert (sint["Target"] == 1).all(), "Hay sinteticas con Target distinto de 1"
    assert sint["patientId"].astype(str).str.startswith("synth_").all(), "Sinteticas con patientId inesperado"
    fuera = set(df_va["patientId"]) | set(df_te["patientId"])
    assert not any(str(p).startswith("synth_") for p in fuera), "Hay sinteticas en Val/Test"


def cargar_train(variante, modo_sin_gan, df_va, df_te):
    """Devuelve (X uint8 (N,224,224), y float32, tabla) del Train de la variante pedida."""
    X_real = np.load(ruta("X_train_clahe.npy"), mmap_mode="r")

    if variante == "sin_gan":
        df_tc = pd.read_csv(ruta("train_completo.csv"))
        assert len(X_real) == len(df_tc), "X_train_clahe.npy no coincide con train_completo.csv"
        # Posicion de cada paciente dentro de X_train_clahe.npy
        posicion = pd.Series(np.arange(len(df_tc)), index=df_tc["patientId"])
        base = pd.read_csv(ruta("train.csv")) if modo_sin_gan == "undersampling" else df_tc
        tabla = base[["patientId", "Target"]].copy()
        tabla["origen"] = "original"
        idx = posicion.loc[tabla["patientId"]].values
        assert (df_tc["Target"].values[idx] == tabla["Target"].values).all(), "Etiquetas incoherentes"
        verificar_sin_fuga(tabla, df_va, df_te)
        X = np.ascontiguousarray(X_real[idx])
    else:
        tabla = pd.read_csv(ruta("train_gan.csv"))[["patientId", "Target", "origen", "fuente", "idx"]]
        fuentes = {"X_train_clahe.npy": X_real, "X_synth.npy": np.load(ruta("X_synth.npy"), mmap_mode="r")}
        verificar_sin_fuga(tabla, df_va, df_te)
        for nombre, arr in fuentes.items():
            filas = tabla.loc[tabla["fuente"] == nombre, "idx"]
            assert len(filas) == 0 or filas.max() < len(arr), f"idx fuera de rango en {nombre}"
        X = np.empty((len(tabla), IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        for nombre, arr in fuentes.items():
            m = (tabla["fuente"] == nombre).values
            if m.any():
                X[m] = arr[tabla["idx"].values[m]]

    return X, tabla["Target"].values.astype(np.float32), tabla


def a_gpu(X, y):
    """Imagenes uint8 (N,1,H,W) y etiquetas a la GPU. La normalizacion se hace por lote."""
    return torch.from_numpy(X).unsqueeze(1).to(DEVICE), torch.from_numpy(y).float().to(DEVICE)


def preparar_lote(xb):
    """uint8 (B,1,H,W) -> float (B,3,H,W): escala a [0,1], replica a 3 canales y normaliza con ImageNet."""
    x = xb.float().div_(255.0).expand(-1, 3, -1, -1)       # 1 canal -> 3 canales (vista, sin copiar)
    return (x - MEAN) / STD


# ===================== 2. MODELO =====================
def crear_modelo():
    """ResNeXt-50 (32x4d) preentrenada en ImageNet. Fine-tuning COMPLETO (todas las capas entrenables)."""
    try:
        m = models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.DEFAULT)
    except Exception as e:
        raise SystemExit("No se pudieron descargar los pesos preentrenados. En Kaggle activa Internet "
                         "(Settings > Internet) o sube los pesos como Dataset.") from e
    m.fc = nn.Sequential(nn.Dropout(P_DROPOUT), nn.Linear(m.fc.in_features, 1))   # 1 logit
    return m


# ===================== 3. EVALUACION Y METRICAS =====================
@torch.no_grad()
def evaluar(modelo, X, y, pos_weight=None, lote=128):
    """Devuelve (loss BCE, probabilidades) en el mismo orden que X."""
    modelo.eval()
    logits = []
    for i in range(0, len(X), lote):
        with torch.autocast(DEVICE.type, enabled=USE_AMP):
            logits.append(modelo(preparar_lote(X[i:i + lote])).squeeze(1).float())
    logits = torch.cat(logits)
    loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight).item()
    return loss, torch.sigmoid(logits).cpu().numpy()


def metricas(y, p, umbral):
    tn, fp, fn, tp = confusion_matrix(y, (p >= umbral).astype(int), labels=[0, 1]).ravel()
    sens, esp = tp / (tp + fn), tn / (tn + fp)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    return {"umbral": round(float(umbral), 4), "sensibilidad": float(sens), "especificidad": float(esp),
            "precision": float(prec), "f1": float(f1), "accuracy": float((tp + tn) / len(y)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ===================== 4. ENTRENAMIENTO =====================
def entrenar(variante, modelo, Xtr, ytr, Xva, yva, cfg, pos_weight=None):
    """Entrena, valida cada epoca (AUC) y guarda el mejor checkpoint. Devuelve (historial, mejor_epoca)."""
    g = torch.Generator(device=DEVICE)
    g.manual_seed(SEED)                                     # mismo barajado en cada ejecucion
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg.lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    N = len(Xtr)
    hist, mejor_auc, mejor_ep, sin_mejora, t0 = [], -1.0, 0, 0, time.time()
    for ep in range(1, cfg.epocas + 1):
        # ---- entrenamiento ----
        modelo.train()
        perm = torch.randperm(N, device=DEVICE, generator=g)
        suma = torch.zeros((), device=DEVICE)
        for i in range(0, N, cfg.batch):
            b = perm[i:i + cfg.batch]
            if len(b) < 2:                                  # BatchNorm necesita mas de 1 muestra
                continue
            xb, yb = preparar_lote(Xtr[b]), ytr[b]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=USE_AMP):
                loss = crit(modelo(xb).squeeze(1), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            suma += loss.detach() * len(b)
        train_loss = suma.item() / N

        # ---- validacion (imagenes reales, distribucion original) ----
        val_loss, p_val = evaluar(modelo, Xva, yva, pos_weight)
        val_auc = float(roc_auc_score(yva.cpu().numpy(), p_val))
        sched.step(val_auc)
        minutos = (time.time() - t0) / 60
        hist.append({"epoca": ep, "train_loss": train_loss, "val_loss": val_loss,
                     "val_auc": val_auc, "lr": opt.param_groups[0]["lr"], "minutos": minutos})
        print(f"[{variante}] Epoca {ep:2d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"val_AUC {val_auc:.4f} | {minutos:.1f} min", flush=True)

        # ---- guardar el mejor checkpoint segun validacion ----
        if val_auc > mejor_auc:
            mejor_auc, mejor_ep, sin_mejora = val_auc, ep, 0
            torch.save(modelo.state_dict(), ruta(f"resnext_{variante}_best.pt"))
        else:
            sin_mejora += 1
        if sin_mejora >= cfg.paciencia:
            print(f"[{variante}] Early stopping."); break
        if minutos >= cfg.max_minutos:
            print(f"[{variante}] Tope de {cfg.max_minutos} min alcanzado."); break
    return hist, mejor_ep


def graficar_curvas(variante, hist, mejor_ep, destino):
    ep = [h["epoca"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(ep, [h["train_loss"] for h in hist], "o-", label="train_loss")
    ax[0].plot(ep, [h["val_loss"] for h in hist], "s-", label="val_loss")
    ax[0].axvline(mejor_ep, color="gray", ls="--", label=f"mejor epoca ({mejor_ep})")
    ax[0].set_title(f"ResNeXt-50 ({variante}): perdida")
    ax[0].set_xlabel("Epoca"); ax[0].set_ylabel("Loss (BCE)"); ax[0].legend()
    ax[1].plot(ep, [h["val_auc"] for h in hist], "o-", color="darkorange")
    ax[1].axvline(mejor_ep, color="gray", ls="--")
    ax[1].set_title("AUC en validacion"); ax[1].set_xlabel("Epoca"); ax[1].set_ylabel("AUC")
    plt.tight_layout(); plt.savefig(destino, dpi=150); plt.close(fig)


# ===================== 5. UNA VARIANTE COMPLETA =====================
def ejecutar_variante(variante, cfg, val, test):
    """Entrena una variante, evalua en Test con el mejor modelo de validacion y guarda todo."""
    df_va, Xva, yva = val
    df_te, Xte, yte = test
    set_seed()                                              # misma inicializacion en ambas variantes

    # Datos de Train de esta variante
    X, y, tabla = cargar_train(variante, cfg.modo_sin_gan, df_va, df_te)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    n_gan = int((tabla["origen"] == "gan").sum())
    print(f"\n===== ResNeXt-50 | {variante} | train {len(y)} (neumonia {n_pos}, de ellas {n_gan} sinteticas; "
          f"sin neumonia {n_neg}) =====")
    Xtr, ytr = a_gpu(X, y)
    del X

    # Si el train esta desbalanceado se pondera la perdida (mismo peso en train y en val)
    pw = torch.tensor(n_neg / n_pos, device=DEVICE) if (variante == "sin_gan" and cfg.modo_sin_gan == "completo") else None

    modelo = crear_modelo().to(DEVICE)
    print(f"Parametros: {sum(p.numel() for p in modelo.parameters()):,}")

    hist, mejor_ep = entrenar(variante, modelo, Xtr, ytr, Xva, yva, cfg, pw)
    print(f"[{variante}] Mejor epoca segun validacion: {mejor_ep}")

    # ---- Test con el MEJOR modelo de validacion ----
    modelo.load_state_dict(torch.load(ruta(f"resnext_{variante}_best.pt"), map_location=DEVICE, weights_only=True))
    _, p_val = evaluar(modelo, Xva, yva)
    _, p_test = evaluar(modelo, Xte, yte)
    y_val, y_test = yva.cpu().numpy().astype(int), yte.cpu().numpy().astype(int)

    # Umbral elegido SOLO con validacion (indice de Youden); en Test no se ajusta nada
    fpr, tpr, thr = roc_curve(y_val, p_val)
    umbral_val = float(thr[np.argmax(tpr - fpr)])

    # Predicciones para la evaluacion comparativa (mismo orden y patientId que test.csv)
    np.savez(ruta(f"resnext_{variante}_test_preds.npz"), y_true=y_test, y_prob=p_test)
    pred = pd.DataFrame({"patientId": df_te["patientId"].values, "y_true": y_test, "y_prob": p_test})
    assert (pred["y_true"].values == df_te["Target"].values).all()
    pred.to_csv(ruta(f"resnext_{variante}_test_predictions.csv"), index=False)

    res = {"auc": float(roc_auc_score(y_test, p_test)), "pr_auc": float(average_precision_score(y_test, p_test)),
           "umbral_0.5": metricas(y_test, p_test, 0.5), "umbral_val": metricas(y_test, p_test, umbral_val)}

    # Historial + configuracion + resultados
    json.dump({"variante": variante,
               "config": {"seed": SEED, "epocas_max": cfg.epocas, "batch": cfg.batch, "lr": cfg.lr,
                          "weight_decay": WEIGHT_DECAY, "dropout": P_DROPOUT, "paciencia": cfg.paciencia,
                          "modo_sin_gan": cfg.modo_sin_gan, "n_train": int(len(y)), "n_sinteticas": n_gan},
               "mejor_epoca": mejor_ep, "historial": hist, "test": res},
              open(ruta(f"resnext_{variante}_historial.json"), "w"), indent=2)
    graficar_curvas(variante, hist, mejor_ep, ruta(f"resnext_{variante}_curvas.png"))

    m = res["umbral_val"]
    print(f"[{variante}] TEST | AUC {res['auc']:.4f} | PR-AUC {res['pr_auc']:.4f} | umbral(val) {m['umbral']} | "
          f"sens {m['sensibilidad']:.3f} | esp {m['especificidad']:.3f} | F1 {m['f1']:.3f}")

    del Xtr, ytr, modelo                                    # libera la GPU antes de la siguiente variante
    torch.cuda.empty_cache()
    return {"variante": variante, "n_train": int(len(y)), "mejor_epoca": mejor_ep, "auc": res["auc"],
            "pr_auc": res["pr_auc"], "sens": m["sensibilidad"], "esp": m["especificidad"], "f1": m["f1"]}


# ===================== MAIN =====================
def parse_args():
    p = argparse.ArgumentParser(description="Fine-tuning de ResNeXt-50 para neumonia (RSNA)")
    p.add_argument("--variante", choices=["sin_gan", "con_gan", "ambas"], default="ambas")
    p.add_argument("--epocas", type=int, default=EPOCAS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--paciencia", type=int, default=PACIENCIA)
    p.add_argument("--max_minutos", type=float, default=MAX_MINUTOS)
    p.add_argument("--modo_sin_gan", choices=["undersampling", "completo"], default=MODO_SIN_GAN)
    return p.parse_args()


def main():
    cfg = parse_args()
    print("Dispositivo:", DEVICE, "| Mixed Precision:", USE_AMP)
    if not USE_AMP:
        print("AVISO: sin GPU el entrenamiento sera extremadamente lento. Activa un acelerador GPU en Kaggle.")

    variantes = ["sin_gan", "con_gan"] if cfg.variante == "ambas" else [cfg.variante]

    # Comprobar archivos ANTES de cargar nada. Si falta algo de la GAN, se avisa con claridad.
    ejecutables = []
    for v in variantes:
        faltan = [f for f in archivos_necesarios(v, cfg.modo_sin_gan) if not os.path.exists(f)]
        if not faltan:
            ejecutables.append(v)
        elif cfg.variante == "ambas" and v == "con_gan":
            print("\nAVISO: se omite 'con_gan' porque aun no existen estos archivos (los genera Persona 1):")
            for f in faltan:
                print("   -", f)
        else:
            raise SystemExit(f"Faltan archivos para '{v}':\n  " + "\n  ".join(faltan))

    # Val y Test se cargan una sola vez y se reutilizan (siempre reales, sin sinteticas)
    df_va, X_va, df_te, X_te = cargar_val_test()
    val = (df_va, *a_gpu(X_va, df_va["Target"].values.astype(np.float32)))
    test = (df_te, *a_gpu(X_te, df_te["Target"].values.astype(np.float32)))

    resumen = [ejecutar_variante(v, cfg, val, test) for v in ejecutables]

    if resumen:
        print("\n===== RESUMEN EN TEST =====")
        print(pd.DataFrame(resumen).set_index("variante").round(4).to_string())
    print("\nArchivos guardados en", OUT_DIR, "(prefijo resnext_<variante>_)")


if __name__ == "__main__":
    main()
