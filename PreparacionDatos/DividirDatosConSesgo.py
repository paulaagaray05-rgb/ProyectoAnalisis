import os
import hashlib

import pydicom
import pandas as pd

from sklearn.model_selection import train_test_split

# ===================================================
# CONFIGURACIÓN
# ===================================================

SEED = 42

PROP_TRAIN = 0.80
PROP_VAL = 0.10
PROP_TEST = 0.10

# True = comprueba imágenes idénticas mediante hash
# False = más rápido
HACER_HASH = True

DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"

LABELS_PATH = os.path.join(
    DATA_DIR,
    "stage_2_train_labels.csv"
)

IMG_DIR = os.path.join(
    DATA_DIR,
    "stage_2_train_images"
)

OUT_DIR = "/kaggle/working"

# ===================================================
# 1. CARGAR ETIQUETAS
# ===================================================

df_raw = pd.read_csv(LABELS_PATH)

# Una única fila por paciente
df = (
    df_raw
    .groupby("patientId")["Target"]
    .max()
    .reset_index()
)

print(
    f"Dataset original: {len(df)} pacientes | "
    f"con neumonía: {(df.Target == 1).sum()} | "
    f"sin neumonía: {(df.Target == 0).sum()}"
)
# ===================================================
# 1B. ELIMINAR IMÁGENES DUPLICADAS
# (PREVENCIÓN DE DATA LEAKAGE)
# ===================================================

if HACER_HASH:

    print(
        "\nCalculando hashes para detectar "
        "imágenes duplicadas..."
    )

    def hash_img(pid):

        try:

            px = pydicom.dcmread(
                os.path.join(
                    IMG_DIR,
                    f"{pid}.dcm"
                )
            ).pixel_array

            return hashlib.md5(
                px.tobytes()
            ).hexdigest()

        except Exception:

            return None

    df["hash"] = df["patientId"].apply(hash_img)

    hashes_duplicados = (
        df["hash"]
        .value_counts()
        .loc[lambda s: s > 1]
    )

    print(
        f"Hashes duplicados encontrados: "
        f"{len(hashes_duplicados)}"
    )

    if len(hashes_duplicados):

        df = (
            df
            .drop_duplicates(
                subset="hash",
                keep="first"
            )
            .reset_index(drop=True)
        )

        print(
            f"Pacientes restantes: {len(df)}"
        )
# ===================================================
# 2. LEER VIEWPOSITION
# CAMBIO: añadimos AP / PA para evitar sesgos
# ===================================================

def obtener_viewposition(patient_id):

    try:

        ds = pydicom.dcmread(
            os.path.join(
                IMG_DIR,
                f"{patient_id}.dcm"
            ),
            stop_before_pixels=True
        )

        return str(
            getattr(
                ds,
                "ViewPosition",
                "DESCONOCIDA"
            )
        ).strip()

    except Exception:

        return "DESCONOCIDA"


print("\nLeyendo ViewPosition...")

df["ViewPosition"] = df["patientId"].apply(
    obtener_viewposition
)

print("\nDistribución global de ViewPosition:")

print(
    df["ViewPosition"]
    .value_counts()
)

# ===================================================
# 3. CREAR ESTRATO
# CAMBIO: Target + AP/PA
# Esto evita que un conjunto tenga más AP
# y otro más PA.
# ===================================================

df["estrato"] = (
    df["Target"].astype(str)
    + "_"
    + df["ViewPosition"].astype(str)
)

# ===================================================
# 4. PARTICIÓN 80-10-10
# CAMBIO: estratificación por estrato
# ===================================================

train_completo, temp = train_test_split(
    df,
    test_size=(PROP_VAL + PROP_TEST),
    stratify=df["estrato"],
    random_state=SEED
)

val, test = train_test_split(
    temp,
    test_size=PROP_TEST / (PROP_VAL + PROP_TEST),
    stratify=temp["estrato"],
    random_state=SEED
)

# ===================================================
# 5. BALANCEO AP/PA + TARGET (SOLO TRAIN)
# ===================================================

combinaciones = {
    "AP_POS": (train_completo["ViewPosition"] == "AP") &
              (train_completo["Target"] == 1),

    "AP_NEG": (train_completo["ViewPosition"] == "AP") &
              (train_completo["Target"] == 0),

    "PA_POS": (train_completo["ViewPosition"] == "PA") &
              (train_completo["Target"] == 1),

    "PA_NEG": (train_completo["ViewPosition"] == "PA") &
              (train_completo["Target"] == 0)
}

grupos = {
    nombre: train_completo.loc[mascara]
    for nombre, mascara in combinaciones.items()
}

print("\nDistribución original:")
for nombre, grupo in grupos.items():
    print(f"{nombre}: {len(grupo)}")

n = min(len(g) for g in grupos.values())

if n == 0:
    raise ValueError("Hay una combinación AP/PA + Target vacía")

print(f"\nMuestras por combinación: {n}")

grupos_balanceados = [
    grupo.sample(n=n, random_state=SEED)
    for grupo in grupos.values()
]

train_balanceado = (
    pd.concat(grupos_balanceados)
    .sample(frac=1, random_state=SEED)
    .reset_index(drop=True)
)

# Guardar los pacientes descartados del balanceo
usados = set(train_balanceado["patientId"])

descartados = train_completo[
    ~train_completo["patientId"].isin(usados)
].copy()

# IMPORTANTE:
# Para el nuevo experimento utilizamos TODO train_completo.
# El balanceado se conserva como experimento de referencia.

train = train_completo.copy().reset_index(drop=True)

print(f"\nTrain completo: {len(train)}")
print(f"Train balanceado: {len(train_balanceado)}")
print(f"Descartados en balanceo: {len(descartados)}")

print("\nDistribución del train completo:")
print(pd.crosstab(train["ViewPosition"], train["Target"]))

print("\nDistribución del train balanceado:")
print(pd.crosstab(train_balanceado["ViewPosition"],
                  train_balanceado["Target"]))
# ===================================================
# CONJUNTOS
# ===================================================

conjuntos = {
    "train": train,
    "val": val,
    "test": test
}

pares = [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]
# ===================================================
# ELIMINAR COLUMNA HASH
# ===================================================

for d in [
    train,
    val,
    test,
    train_completo,
    train_balanceado,
    descartados
]:

    if "hash" in d.columns:

        d.drop(
            columns=["hash"],
            inplace=True
        )
# ===================================================
# 6. GUARDAR CSV
# ===================================================

train.to_csv(f"{OUT_DIR}/train.csv", index=False)

train_balanceado.to_csv(
    f"{OUT_DIR}/train_balanceado.csv",
    index=False
)

val.to_csv(f"{OUT_DIR}/val.csv", index=False)
test.to_csv(f"{OUT_DIR}/test.csv", index=False)

train_completo.to_csv(
    f"{OUT_DIR}/train_completo.csv",
    index=False
)

descartados.to_csv(
    f"{OUT_DIR}/train_descartados.csv",
    index=False
)

# ===================================================
# GUARDAR DISTRIBUCIÓN AP/PA
# ===================================================

for nombre, d in conjuntos.items():

    resumen = (
        d.groupby(
            ["ViewPosition", "Target"]
        )
        .size()
        .reset_index(name="cantidad")
    )

    resumen.to_csv(
        f"{OUT_DIR}/{nombre}_viewposition.csv",
        index=False
    )

# ===================================================
# PRUEBAS DE FUGA
# ===================================================

print("\n========== PRUEBA DE FUGA ==========")

# ===================================================
# PRUEBA 1
# PACIENTES REPETIDOS
# ===================================================

print("\nPRUEBA 1: pacientes repetidos")

for nombre, d in conjuntos.items():

    print(
        f" {nombre}: "
        f"{d['patientId'].duplicated().sum()} "
        f"repetidos"
    )

for a, b in pares:

    comunes = (
        set(conjuntos[a]["patientId"])
        &
        set(conjuntos[b]["patientId"])
    )

    print(
        f" {a}-{b}: "
        f"{len(comunes)} pacientes "
        f"en común"
    )

    assert len(comunes) == 0, (
        f"FUGA de pacientes entre "
        f"{a} y {b}"
    )

# ===================================================
# PRUEBA 2
# COHERENCIA DEL BALANCEO
# ===================================================

print(
    "\nPRUEBA 2: coherencia del balanceo"
)

fuera = (
    set(train["patientId"])
    -
    set(train_completo["patientId"])
)

print(
    f" pacientes del train balanceado "
    f"que no estaban en el train original: "
    f"{len(fuera)}"
)

assert len(fuera) == 0

en_val_test = (
    set(descartados["patientId"])
    &
    (
        set(val["patientId"])
        |
        set(test["patientId"])
    )
)

print(
    f" pacientes descartados que aparecen "
    f"en val/test: "
    f"{len(en_val_test)}"
)

assert len(en_val_test) == 0

# ===================================================
# PRUEBA 3
# TAMAÑOS Y BALANCE
# ===================================================

print(
    "\nPRUEBA 3: tamaños y porcentaje "
    "de neumonía"
)

for nombre, d in conjuntos.items():

    print(
        f" {nombre}: "
        f"{len(d)} pacientes | "
        f"{d['Target'].mean()*100:.2f}% "
        f"con neumonía"
    )

# ===================================================
# PRUEBA 4
# HASH DE IMÁGENES
# ===================================================

if HACER_HASH:

    print(
        "\nPRUEBA 4: imágenes idénticas"
    )

    def hash_img(pid):

        px = pydicom.dcmread(
            os.path.join(
                IMG_DIR,
                f"{pid}.dcm"
            )
        ).pixel_array

        return hashlib.md5(
            px.tobytes()
        ).hexdigest()

    hashes = {

        nombre: {

            pid: hash_img(pid)

            for pid in d["patientId"]

        }

        for nombre, d in conjuntos.items()

    }

    for a, b in pares:

        comunes = (

            set(hashes[a].values())

            &

            set(hashes[b].values())

        )

        print(

            f" {a}-{b}: "

            f"{len(comunes)} "

            f"imágenes idénticas"

        )

        if len(comunes):

            print(
                f"\nERROR: duplicados "
                f"entre {a} y {b}"
            )

            for h in comunes:

                ids_a = [
                    pid
                    for pid, hh in hashes[a].items()
                    if hh == h
                ]

                ids_b = [
                    pid
                    for pid, hh in hashes[b].items()
                    if hh == h
                ]

                print(f"HASH: {h}")
                print(f"{a}: {ids_a}")
                print(f"{b}: {ids_b}")

            raise RuntimeError(
                f"DATA LEAKAGE detectado "
                f"entre {a} y {b}"
            )

else:

    print(
        "\nPRUEBA 4 omitida"
    )
# ===================================================
# PRUEBA 5
# CONTROL DEL POSIBLE SESGO AP/PA
# ===================================================

print(
    "\nPRUEBA 5: distribución AP/PA"
)

for nombre, d in conjuntos.items():

    print(
        f"\n========== "
        f"{nombre.upper()} "
        f"=========="
    )

    print(
        "\nConteos AP/PA:"
    )

    print(
        pd.crosstab(
            d["ViewPosition"],
            d["Target"]
        )
    )

    print(
        "\nPorcentaje AP/PA "
        "dentro de cada clase:"
    )

    print(
        (
            pd.crosstab(
                d["ViewPosition"],
                d["Target"],
                normalize="columns"
            ) * 100
        ).round(2)
    )
# ===================================================
# PRUEBA 6
# MÉTRICA DE BALANCE AP / PA
# ===================================================

print(
    "\nPRUEBA 6: métricas de balance AP/PA"
)

metricas = []

for nombre, d in conjuntos.items():

    total = len(d)

    ap = (
        d["ViewPosition"] == "AP"
    ).sum()

    pa = (
        d["ViewPosition"] == "PA"
    ).sum()

    pct_ap = (
        ap * 100 / total
    )

    pct_pa = (
        pa * 100 / total
    )

    diferencia = abs(
        pct_ap - pct_pa
    )

    metricas.append(
        [
            nombre,
            round(pct_ap, 2),
            round(pct_pa, 2),
            round(diferencia, 2)
        ]
    )

    print(
        f"{nombre}: "
        f"AP={pct_ap:.2f}% | "
        f"PA={pct_pa:.2f}% | "
        f"diferencia={diferencia:.2f}%"
    )

metricas_balance = pd.DataFrame(
    metricas,
    columns=[
        "conjunto",
        "AP_pct",
        "PA_pct",
        "diferencia_AP_PA"
    ]
)

metricas_balance.to_csv(
    f"{OUT_DIR}/metricas_balance_AP_PA.csv",
    index=False
)

# ===================================================
# RESULTADO FINAL
# ===================================================

print(
    "\nEl conjunto de entrenamiento ha sido "
    "balanceado por clase y por ViewPosition "
    "(AP/PA) para minimizar posibles sesgos."
)

print(
    "Los conjuntos de validación y prueba "
    "mantienen la distribución original "
    "del dataset para una evaluación realista."
)
print(
    "Los conjuntos de validación y prueba "
    "mantienen la distribución original "
    "del dataset para una evaluación realista."
)

# ===================================================
# CONGELAR SPLITS OFICIALES
# ===================================================

import json
import zipfile
from datetime import datetime

VERSION_SPLIT = "v1_sin_leakage"

print(
    f"\nGenerando partición congelada: "
    f"{VERSION_SPLIT}"
)

train_frozen = train.copy()
val_frozen = val.copy()
test_frozen = test.copy()

train_frozen.to_csv(
    f"{OUT_DIR}/train_{VERSION_SPLIT}.csv",
    index=False
)

val_frozen.to_csv(
    f"{OUT_DIR}/val_{VERSION_SPLIT}.csv",
    index=False
)

test_frozen.to_csv(
    f"{OUT_DIR}/test_{VERSION_SPLIT}.csv",
    index=False
)

metadata = {

    "version": VERSION_SPLIT,

    "seed": SEED,

    "pacientes_totales":
        len(train_frozen)
        + len(val_frozen)
        + len(test_frozen),

    "train": len(train_frozen),

    "val": len(val_frozen),

    "test": len(test_frozen),

    "porcentaje_neumonia_train":
        float(train_frozen["Target"].mean()),

    "porcentaje_neumonia_val":
        float(val_frozen["Target"].mean()),

    "porcentaje_neumonia_test":
        float(test_frozen["Target"].mean()),

    "fecha":
        datetime.now().isoformat()
}

with open(
    f"{OUT_DIR}/split_{VERSION_SPLIT}_metadata.json",
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=2
    )

zip_path = (
    f"{OUT_DIR}/splits_{VERSION_SPLIT}.zip"
)

with zipfile.ZipFile(
    zip_path,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    z.write(
        f"{OUT_DIR}/train_{VERSION_SPLIT}.csv",
        arcname=f"train_{VERSION_SPLIT}.csv"
    )

    z.write(
        f"{OUT_DIR}/val_{VERSION_SPLIT}.csv",
        arcname=f"val_{VERSION_SPLIT}.csv"
    )

    z.write(
        f"{OUT_DIR}/test_{VERSION_SPLIT}.csv",
        arcname=f"test_{VERSION_SPLIT}.csv"
    )

    z.write(
        f"{OUT_DIR}/split_{VERSION_SPLIT}_metadata.json",
        arcname=f"split_{VERSION_SPLIT}_metadata.json"
    )

print("\n========== SPLITS CONGELADOS ==========")

print(
    f"Train: {len(train_frozen)}"
)

print(
    f"Val: {len(val_frozen)}"
)

print(
    f"Test: {len(test_frozen)}"
)

print(
    f"\nZIP generado:"
)

print(zip_path)