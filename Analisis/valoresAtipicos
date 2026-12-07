import os
import numpy as np
import pandas as pd
import pydicom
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

        img = ds.pixel_array.astype(
            np.float32
        )

        intensidad_media = float(
            np.mean(img)
        )

        contraste = float(
            np.std(img)
        )

        porcentaje_negro = float(
            np.mean(img < 10) * 100
        )

        lap = (
            img[:-2, 1:-1]
            + img[2:, 1:-1]
            + img[1:-1, :-2]
            + img[1:-1, 2:]
            - 4.0 * img[1:-1, 1:-1]
        )

        nitidez = float(
            np.var(lap)
        )

        view_position = ds.get(
            "ViewPosition",
            "Unknown"
        )

        datos.append([
            patient_id,
            view_position,
            intensidad_media,
            contraste,
            porcentaje_negro,
            nitidez
        ])

    return pd.DataFrame(
        datos,
        columns=[
            "patientId",
            "ViewPosition",
            "intensidad_media",
            "contraste",
            "porcentaje_negro",
            "nitidez"
        ]
    )


# ==================================================
# ESTADÍSTICAS
# ==================================================

def mostrar_estadisticas(df):

    variables = [
        "intensidad_media",
        "contraste",
        "porcentaje_negro",
        "nitidez"
    ]

    for variable in variables:

        print(
            f"\n=== {variable.upper()} ==="
        )

        print(
            df[variable].describe()
        )


# ==================================================
# DETECCIÓN DE OUTLIERS (IQR)
# ==================================================

def detectar_outliers(
    df,
    variable
):

    q1 = df[variable].quantile(0.25)
    q3 = df[variable].quantile(0.75)

    iqr = q3 - q1

    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr

    outliers = df[
        (df[variable] < lim_inf)
        | (df[variable] > lim_sup)
    ]

    print(
        f"\n=== OUTLIERS: {variable} ==="
    )

    print(
        f"Límite inferior: {lim_inf:.2f}"
    )

    print(
        f"Límite superior: {lim_sup:.2f}"
    )

    print(
        f"Outliers detectados: {len(outliers)}"
    )

    return (
        outliers,
        lim_inf,
        lim_sup
    )


# ==================================================
# HISTOGRAMA
# ==================================================

def mostrar_histograma(
    df,
    variable,
    lim_inf,
    lim_sup
):

    plt.figure(figsize=(10, 6))

    plt.hist(
        df[variable],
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
        f"Distribución de {variable}"
    )

    plt.xlabel(variable)

    plt.ylabel(
        "Número de imágenes"
    )

    plt.legend()

    plt.tight_layout()
    plt.show()


# ==================================================
# BOXPLOT
# ==================================================

def mostrar_boxplot(
    df,
    variable
):

    plt.figure(
        figsize=(6, 5)
    )

    plt.boxplot(
        df[variable],
        patch_artist=True
    )

    plt.title(
        f"Boxplot de {variable}"
    )

    plt.ylabel(
        variable
    )

    plt.tight_layout()
    plt.show()


# ==================================================
# INTERPRETACIÓN DEL BRILLO
# ==================================================

def interpretar_intensidad(
    df,
    outliers,
    lim_inf
):

    oscuros = outliers[
        outliers["intensidad_media"]
        < lim_inf
    ]

    if len(oscuros) == 0:
        return

    fondo_dataset = (
        df["porcentaje_negro"]
        .mean()
    )

    fondo_oscuros = (
        oscuros["porcentaje_negro"]
        .mean()
    )

    print(
        "\n=== INTERPRETACIÓN ==="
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
            "\nLos outliers parecen influenciados por el fondo negro."
        )

    else:

        print(
            "\nEl fondo negro no explica por sí solo los outliers."
        )


# ==================================================
# IMÁGENES EXTREMAS
# ==================================================

def mostrar_extremos(
    df,
    variable
):

    extremos = pd.concat([
        df.nsmallest(4, variable),
        df.nlargest(4, variable)
    ])

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(14, 7)
    )

    for ax, (_, row) in zip(
        axes.flatten(),
        extremos.iterrows()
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
            f"{row[variable]:.2f}"
        )

        ax.axis("off")

    plt.suptitle(
        f"Valores extremos de {variable}"
    )

    plt.tight_layout()
    plt.show()


# ==================================================
# ANALIZAR GRUPO
# ==================================================

def analizar_grupo(
    nombre,
    df
):

    print("\n")
    print("=" * 70)
    print(nombre)
    print("=" * 70)

    print(
        f"Número de imágenes: {len(df)}"
    )

    mostrar_estadisticas(
        df
    )

    variables = [
        "intensidad_media",
        "contraste",
        "porcentaje_negro",
        "nitidez"
    ]

    for variable in variables:

        outliers, lim_inf, lim_sup = (
            detectar_outliers(
                df,
                variable
            )
        )

        mostrar_histograma(
            df,
            variable,
            lim_inf,
            lim_sup
        )

        mostrar_boxplot(
            df,
            variable
        )

        mostrar_extremos(
            df,
            variable
        )

        if variable == "intensidad_media":

            interpretar_intensidad(
                df,
                outliers,
                lim_inf
            )
# ==================================================
# COMPARATIVA FINAL AP VS PA
# ==================================================

def comparativa_ap_pa(df):

    print("\n")
    print("=" * 70)
    print("COMPARATIVA FINAL AP VS PA")
    print("=" * 70)

    variables = {
        "BRILLO": "intensidad_media",
        "CONTRASTE": "contraste",
        "FONDO NEGRO": "porcentaje_negro",
        "NITIDEZ": "nitidez"
    }

    resultados = []

    for categoria, variable in variables.items():

        df_ap = df[df["ViewPosition"] == "AP"]
        df_pa = df[df["ViewPosition"] == "PA"]

        # ------------------------------------------
        # OUTLIERS AP
        # ------------------------------------------

        q1_ap = df_ap[variable].quantile(0.25)
        q3_ap = df_ap[variable].quantile(0.75)

        iqr_ap = q3_ap - q1_ap

        lim_inf_ap = q1_ap - 1.5 * iqr_ap
        lim_sup_ap = q3_ap + 1.5 * iqr_ap

        outliers_ap = df_ap[
            (df_ap[variable] < lim_inf_ap)
            | (df_ap[variable] > lim_sup_ap)
        ]

        # ------------------------------------------
        # OUTLIERS PA
        # ------------------------------------------

        q1_pa = df_pa[variable].quantile(0.25)
        q3_pa = df_pa[variable].quantile(0.75)

        iqr_pa = q3_pa - q1_pa

        lim_inf_pa = q1_pa - 1.5 * iqr_pa
        lim_sup_pa = q3_pa + 1.5 * iqr_pa

        outliers_pa = df_pa[
            (df_pa[variable] < lim_inf_pa)
            | (df_pa[variable] > lim_sup_pa)
        ]

        # ------------------------------------------
        # ESTADÍSTICAS
        # ------------------------------------------

        resultados.append({

            "Categoría": categoria,

            "Media AP": df_ap[variable].mean(),
            "Media PA": df_pa[variable].mean(),

            "Mediana AP": df_ap[variable].median(),
            "Mediana PA": df_pa[variable].median(),

            "Std AP": df_ap[variable].std(),
            "Std PA": df_pa[variable].std(),

            "Outliers AP": len(outliers_ap),
            "Outliers PA": len(outliers_pa),

            "% Outliers AP":
                len(outliers_ap)
                / len(df_ap)
                * 100,

            "% Outliers PA":
                len(outliers_pa)
                / len(df_pa)
                * 100
        })

        # ------------------------------------------
        # COMPARACIÓN VISUAL
        # ------------------------------------------

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(13, 5)
        )

        # HISTOGRAMA AP / PA

        axes[0].hist(
            df_ap[variable],
            bins=50,
            alpha=0.6,
            label="AP"
        )

        axes[0].hist(
            df_pa[variable],
            bins=50,
            alpha=0.6,
            label="PA"
        )

        axes[0].set_title(
            f"{categoria} - Distribución AP vs PA"
        )

        axes[0].set_xlabel(variable)
        axes[0].set_ylabel("Número de imágenes")

        axes[0].legend()

        # BOXPLOT AP / PA

        axes[1].boxplot(
            [
                df_ap[variable],
                df_pa[variable]
            ],
            tick_labels=[
                "AP",
                "PA"
            ],
            patch_artist=True
        )

        axes[1].set_title(
            f"{categoria} - Boxplot AP vs PA"
        )

        axes[1].set_ylabel(variable)

        plt.tight_layout()
        plt.show()

    # ----------------------------------------------
    # TABLA FINAL
    # ----------------------------------------------

    comparativa = pd.DataFrame(
        resultados
    )

    print("\n")
    print("=" * 70)
    print("RESUMEN ESTADÍSTICO AP VS PA")
    print("=" * 70)

    print(
        comparativa.round(2).to_string(
            index=False
        )
    )

    return comparativa

# ==================================================
# MAIN
# ==================================================

def main():

    df = cargar_dataset()

    print(
        "\n=== DISTRIBUCIÓN AP / PA ==="
    )

    print(
        df["ViewPosition"]
        .value_counts()
    )

    df_ap = df[
        df["ViewPosition"] == "AP"
    ]

    df_pa = df[
        df["ViewPosition"] == "PA"
    ]

    analizar_grupo(
        "PROYECCIÓN AP",
        df_ap
    )

    analizar_grupo(
        "PROYECCIÓN PA",
        df_pa
    )
# ==============================================
# COMPARATIVA FINAL AP VS PA
# ==============================================

    comparativa_ap_pa(df)

if __name__ == "__main__":
    main()