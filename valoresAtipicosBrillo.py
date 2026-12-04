import os
import pandas as pd
import pydicom
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ==================================================
# RUTAS
# ==================================================

DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"

IMG_DIR = os.path.join(
    DATA_DIR,
    "stage_2_train_images"
)

LABELS_PATH = os.path.join(
    DATA_DIR,
    "stage_2_train_labels.csv"
)

# ==================================================
# CARGA DEL DATASET
# ==================================================

def cargar_dataset():

    datos = []

    for file in tqdm(os.listdir(IMG_DIR)):

        if not file.endswith(".dcm"):
            continue

        patient_id = file[:-4]

        ds = pydicom.dcmread(
            os.path.join(IMG_DIR, file),
            stop_before_pixels=False
        )

        img = ds.pixel_array

        datos.append([
            patient_id,
            ds.get("ViewPosition", "Unknown"),
            img.mean(),
            np.mean(img < 10) * 100
        ])

    df = pd.DataFrame(
        datos,
        columns=[
            "patientId",
            "ViewPosition",
            "intensidad_media",
            "porcentaje_negro"
        ]
    )

    labels = pd.read_csv(LABELS_PATH)

    labels = (
        labels.groupby("patientId")["Target"]
        .max()
        .reset_index()
    )

    df = df.merge(
        labels,
        on="patientId",
        how="inner"
    )

    return df

# ==================================================
# OUTLIERS
# ==================================================

def detectar_outliers(df):

    q1 = df["intensidad_media"].quantile(0.25)
    q3 = df["intensidad_media"].quantile(0.75)

    iqr = q3 - q1

    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr

    outliers = df[
        (df["intensidad_media"] < lim_inf) |
        (df["intensidad_media"] > lim_sup)
    ]

    return outliers, lim_inf, lim_sup

# ==================================================
# AP / PA
# ==================================================

def analizar_ap_pa(df):

    print("\n=== DISTRIBUCIÓN AP/PA ===")

    print(
        df["ViewPosition"]
        .value_counts()
    )

    print(
        "\n=== INTENSIDAD MEDIA POR AP/PA ==="
    )

    print(
        df.groupby("ViewPosition")
        ["intensidad_media"]
        .describe()
    )

# ==================================================
# SESGO AP/PA Y NEUMONÍA
# ==================================================

def analizar_sesgo(df):

    print(
        "\n=== NEUMONÍA POR PROYECCIÓN ==="
    )

    tabla = pd.crosstab(
        df["ViewPosition"],
        df["Target"]
    )

    print(tabla)

    porcentajes = pd.crosstab(
        df["ViewPosition"],
        df["Target"],
        normalize="index"
    ) * 100

    print(
        "\n=== PORCENTAJES ==="
    )

    print(
        porcentajes.round(2)
    )

    porcentajes.plot(
        kind="bar",
        stacked=True,
        figsize=(7,5)
    )

    plt.title(
        "Neumonía según AP y PA"
    )

    plt.ylabel("%")

    plt.tight_layout()
    plt.show()

# ==================================================
# OUTLIERS
# ==================================================

def interpretar(df, outliers, lim_inf):

    fondo_total = (
        df["porcentaje_negro"].mean()
    )

    fondo_outliers = (
        outliers[
            outliers["intensidad_media"] < lim_inf
        ]["porcentaje_negro"]
        .mean()
    )

    print(
        f"\nFondo negro dataset: "
        f"{fondo_total:.2f}%"
    )

    print(
        f"Fondo negro outliers: "
        f"{fondo_outliers:.2f}%"
    )

# ==================================================
# VISUALIZACIÓN OUTLIERS
# ==================================================

def mostrar_outliers(df, lim_inf, lim_sup):

    ejemplos = pd.concat([
        df[df["intensidad_media"] < lim_inf].head(4),
        df[df["intensidad_media"] > lim_sup].head(4)
    ])

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(14,7)
    )

    for ax, (_, row) in zip(
        axes.flat,
        ejemplos.iterrows()
    ):

        img = pydicom.dcmread(
            os.path.join(
                IMG_DIR,
                f"{row['patientId']}.dcm"
            )
        ).pixel_array

        ax.imshow(
            img,
            cmap="gray"
        )

        ax.set_title(
            f"{row['ViewPosition']}\n"
            f"I={row['intensidad_media']:.1f}"
        )

        ax.axis("off")

    plt.tight_layout()
    plt.show()

# ==================================================
# PARTICIÓN ESTRATIFICADA
# ==================================================

def dividir_dataset(df):

    df["estrato"] = (
        df["Target"].astype(str)
        + "_"
        + df["ViewPosition"]
    )

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["estrato"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["estrato"]
    )

    return train_df, val_df, test_df

# ==================================================
# COMPROBACIÓN DE FUGAS DE DATOS
# ==================================================

def comprobar_fugas(train_df, val_df, test_df):

    train_ids = set(train_df["patientId"])
    val_ids = set(val_df["patientId"])
    test_ids = set(test_df["patientId"])

    fuga_train_val = len(
        train_ids.intersection(val_ids)
    )

    fuga_train_test = len(
        train_ids.intersection(test_ids)
    )

    fuga_val_test = len(
        val_ids.intersection(test_ids)
    )

    print(
        "\n=== COMPROBACIÓN DE FUGAS ==="
    )

    print(
        f"Train-Val: {fuga_train_val}"
    )

    print(
        f"Train-Test: {fuga_train_test}"
    )

    print(
        f"Val-Test: {fuga_val_test}"
    )

    if (
        fuga_train_val == 0 and
        fuga_train_test == 0 and
        fuga_val_test == 0
    ):
        print(
            "✅ No se detectan fugas de pacientes."
        )

# ==================================================
# MAIN
# ==================================================

df = cargar_dataset()

outliers, lim_inf, lim_sup = detectar_outliers(df)

analizar_ap_pa(df)

analizar_sesgo(df)

interpretar(
    df,
    outliers,
    lim_inf
)

mostrar_outliers(
    df,
    lim_inf,
    lim_sup
)

train_df, val_df, test_df = dividir_dataset(df)

comprobar_fugas(
    train_df,
    val_df,
    test_df
)

print("\n=== TAMAÑOS ===")

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

train_df.to_csv(
    "/kaggle/working/train.csv",
    index=False
)

val_df.to_csv(
    "/kaggle/working/validation.csv",
    index=False
)

test_df.to_csv(
    "/kaggle/working/test.csv",
    index=False
)