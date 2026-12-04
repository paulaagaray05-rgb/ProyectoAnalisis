# src/analysis/ap_pa_analysis.py

import os
import pandas as pd
import pydicom
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.stats import chi2_contingency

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
            ),
            stop_before_pixels=True
        )

        datos.append([
            patient_id,
            ds.get(
                "ViewPosition",
                "Unknown"
            )
        ])

    df = pd.DataFrame(
        datos,
        columns=[
            "patientId",
            "ViewPosition"
        ]
    )

    labels = pd.read_csv(
        LABELS_PATH
    )

    labels = (
        labels.groupby(
            "patientId"
        )["Target"]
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
# DISTRIBUCIÓN AP / PA
# ==================================================

def analizar_proyecciones(df):

    conteo = (
        df["ViewPosition"]
        .value_counts()
    )

    print(
        "\n=== DISTRIBUCIÓN AP / PA ==="
    )

    print(conteo)

    plt.figure(figsize=(6, 4))

    conteo.plot(
        kind="bar",
        color=["steelblue", "orange"]
    )

    plt.title(
        "Distribución de proyecciones AP y PA"
    )

    plt.ylabel(
        "Número de radiografías"
    )

    plt.tight_layout()
    plt.show()

    return conteo


# ==================================================
# NEUMONÍA POR PROYECCIÓN
# ==================================================

def analizar_neumonia_por_proyeccion(df):

    tabla = pd.crosstab(
        df["ViewPosition"],
        df["Target"]
    )

    porcentajes = pd.crosstab(
        df["ViewPosition"],
        df["Target"],
        normalize="index"
    ) * 100

    print(
        "\n=== NEUMONÍA POR PROYECCIÓN ==="
    )

    print(tabla)

    print(
        "\n=== PORCENTAJES ==="
    )

    print(
        porcentajes.round(2)
    )

    porcentajes.plot(
        kind="bar",
        stacked=True,
        figsize=(7, 5)
    )

    plt.title(
        "Distribución de neumonía según proyección"
    )

    plt.ylabel(
        "Porcentaje (%)"
    )

    plt.legend([
        "No neumonía",
        "Neumonía"
    ])

    plt.tight_layout()
    plt.show()

    return tabla, porcentajes


# ==================================================
# TEST CHI-CUADRADO
# ==================================================

def analizar_sesgo(tabla):

    chi2, p, _, _ = chi2_contingency(
        tabla
    )

    existe_sesgo = p < 0.05

    print(
        "\n=== TEST CHI-CUADRADO ==="
    )

    print(
        f"Chi²: {chi2:.4f}"
    )

    print(
        f"p-value: {p:.10f}"
    )

    if existe_sesgo:

        print(
            "\nExiste una asociación "
            "estadísticamente significativa "
            "entre la proyección radiográfica "
            "y la presencia de neumonía."
        )

        print(
            "Se recomienda una partición "
            "estratificada utilizando "
            "Target + ViewPosition."
        )

    else:

        print(
            "\nNo se ha detectado una "
            "asociación estadísticamente "
            "significativa."
        )

    return chi2, p, existe_sesgo


# ==================================================
# CREACIÓN DE ESTRATOS
# ==================================================

def crear_estrato(df):

    return (
        df["Target"].astype(str)
        + "_"
        + df["ViewPosition"]
    )

# ==================================================
# MAIN
# ==================================================

def main():

    df = cargar_dataset()

    conteo = analizar_proyecciones(df)

    tabla, porcentajes = (
        analizar_neumonia_por_proyeccion(df)
    )

    chi2, p, existe_sesgo = (
        analizar_sesgo(tabla)
    )

if __name__ == "__main__":

    main()