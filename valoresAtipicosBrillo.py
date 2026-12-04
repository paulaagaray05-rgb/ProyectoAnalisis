# src/analysis/outliers.py

import os
import pandas as pd
import pydicom
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==================================================
# RUTAS
# ==================================================

DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"

IMG_DIR = os.path.join(
    DATA_DIR,
    "stage_2_train_images"
)

# ==================================================
# CARGA DEL DATASET
# ==================================================

def cargar_dataset():

    datos = []

    for file in tqdm(
        os.listdir(IMG_DIR),
        desc="Leyendo DICOM"
    ):

        if not file.endswith(".dcm"):
            continue

        patient_id = file[:-4]

        ds = pydicom.dcmread(
            os.path.join(
                IMG_DIR,
                file
            )
        )

        img = ds.pixel_array

        datos.append([
            patient_id,
            img.mean(),
            np.mean(img < 10) * 100
        ])

    df = pd.DataFrame(
        datos,
        columns=[
            "patientId",
            "intensidad_media",
            "porcentaje_negro"
        ]
    )

    return df

# ==================================================
# ESTADÍSTICAS DESCRIPTIVAS
# ==================================================

def mostrar_estadisticas(df):

    print(
        "\n=== INTENSIDAD MEDIA ==="
    )

    print(
        df["intensidad_media"]
        .describe()
    )

    print(
        "\n=== FONDO NEGRO (%) ==="
    )

    print(
        df["porcentaje_negro"]
        .describe()
    )

# ==================================================
# DETECCIÓN DE OUTLIERS
# ==================================================

def detectar_outliers(df):

    q1 = (
        df["intensidad_media"]
        .quantile(0.25)
    )

    q3 = (
        df["intensidad_media"]
        .quantile(0.75)
    )

    iqr = q3 - q1

    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr

    outliers = df[
        (df["intensidad_media"] < lim_inf) |
        (df["intensidad_media"] > lim_sup)
    ]

    print(
        "\n=== OUTLIERS ==="
    )

    print(
        f"Límite inferior: "
        f"{lim_inf:.2f}"
    )

    print(
        f"Límite superior: "
        f"{lim_sup:.2f}"
    )

    print(
        f"Outliers detectados: "
        f"{len(outliers)}"
    )

    return outliers, lim_inf, lim_sup

# ==================================================
# HISTOGRAMA
# ==================================================

def mostrar_histograma(
    df,
    lim_inf,
    lim_sup
):

    plt.figure(
        figsize=(10,6)
    )

    plt.hist(
        df["intensidad_media"],
        bins=50,
        edgecolor="black"
    )

    plt.axvline(
        lim_inf,
        color="red",
        linestyle="--",
        label="Límite inferior"
    )

    plt.axvline(
        lim_sup,
        color="red",
        linestyle="--",
        label="Límite superior"
    )

    plt.title(
        "Distribución de intensidad media"
    )

    plt.xlabel(
        "Intensidad media"
    )

    plt.ylabel(
        "Número de imágenes"
    )

    plt.legend()

    plt.tight_layout()
    plt.show()

# ==================================================
# BOXPLOT
# ==================================================

def mostrar_boxplot(df):

    plt.figure(
        figsize=(6,5)
    )

    plt.boxplot(
        df["intensidad_media"],
        patch_artist=True
    )

    plt.title(
        "Boxplot de intensidad media"
    )

    plt.ylabel(
        "Intensidad media"
    )

    plt.tight_layout()
    plt.show()

# ==================================================
# INTERPRETACIÓN
# ==================================================

def interpretar_outliers(
    df,
    outliers,
    lim_inf
):

    oscuros = outliers[
        outliers["intensidad_media"] < lim_inf
    ]

    fondo_dataset = (
        df["porcentaje_negro"]
        .mean()
    )

    fondo_oscuros = (
        oscuros["porcentaje_negro"]
        .mean()
    )

    porcentaje_outliers = (
        len(outliers) /
        len(df)
    ) * 100

    print(
        "\n=== INTERPRETACIÓN ==="
    )

    print(
        f"Porcentaje de outliers: "
        f"{porcentaje_outliers:.2f}%"
    )

    print(
        f"Fondo negro dataset: "
        f"{fondo_dataset:.2f}%"
    )

    print(
        f"Fondo negro outliers oscuros: "
        f"{fondo_oscuros:.2f}%"
    )

    if fondo_oscuros > fondo_dataset * 1.5:

        print(
            "\nLos valores atípicos "
            "parecen estar influenciados "
            "por el encuadre y la cantidad "
            "de fondo negro."
        )

    else:

        print(
            "\nEl fondo negro no explica "
            "por sí solo los valores atípicos."
        )

# ==================================================
# VISUALIZACIÓN DE OUTLIERS
# ==================================================

def mostrar_outliers(
    df,
    lim_inf,
    lim_sup
):

    oscuros = df[
        df["intensidad_media"] < lim_inf
    ].head(4)

    brillantes = df[
        df["intensidad_media"] > lim_sup
    ].head(4)

    ejemplos = pd.concat([
        oscuros,
        brillantes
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
            f"I={row['intensidad_media']:.1f}\n"
            f"N={row['porcentaje_negro']:.1f}%"
        )

        ax.axis("off")

    plt.suptitle(
        "Radiografías con intensidad atípica"
    )

    plt.tight_layout()
    plt.show()

# ==================================================
# MAIN
# ==================================================

def main():

    df = cargar_dataset()

    mostrar_estadisticas(df)

    outliers, lim_inf, lim_sup = detectar_outliers(df)

    mostrar_histograma(
        df,
        lim_inf,
        lim_sup
    )

    mostrar_boxplot(df)

    interpretar_outliers(
        df,
        outliers,
        lim_inf
    )

    mostrar_outliers(
        df,
        lim_inf,
        lim_sup
    )

if __name__ == "__main__":

    main()