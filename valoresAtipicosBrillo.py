# ==========================================
# IMPORTACIÓN DE LIBRERÍAS
# ==========================================

import os
import pandas as pd
import pydicom
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==========================================
# CARPETA DEL DATASET
# ==========================================

IMG_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge/stage_2_train_images"

# ==========================================
# EXTRACCIÓN DE CARACTERÍSTICAS
# ==========================================

datos = []

for file in tqdm(os.listdir(IMG_DIR)):

    if not file.endswith(".dcm"):
        continue

    patient_id = file[:-4]

    img = pydicom.dcmread(
        os.path.join(IMG_DIR, file)
    ).pixel_array

    # Intensidad media
    intensidad_media = img.mean()

    # Fondo negro (%)
    porcentaje_negro = np.mean(img < 10) * 100

    datos.append([
        patient_id,
        intensidad_media,
        porcentaje_negro
    ])

# ==========================================
# CREACIÓN DEL DATAFRAME
# ==========================================

df_int = pd.DataFrame(
    datos,
    columns=[
        "patientId",
        "intensidad_media",
        "porcentaje_negro"
    ]
)

# ==========================================
# ESTADÍSTICAS DESCRIPTIVAS
# ==========================================

print("\n=== INTENSIDAD MEDIA ===")
print(df_int["intensidad_media"].describe())

print("\n=== PORCENTAJE DE FONDO NEGRO ===")
print(df_int["porcentaje_negro"].describe())

# ==========================================
# DETECCIÓN DE OUTLIERS (IQR)
# ==========================================

Q1 = df_int["intensidad_media"].quantile(0.25)
Q3 = df_int["intensidad_media"].quantile(0.75)

IQR = Q3 - Q1

lim_inf = Q1 - 1.5 * IQR
lim_sup = Q3 + 1.5 * IQR

outliers = df_int[
    (df_int["intensidad_media"] < lim_inf) |
    (df_int["intensidad_media"] > lim_sup)
]

print("\n=== DETECCIÓN DE OUTLIERS ===")
print(f"Límite inferior: {lim_inf:.2f}")
print(f"Límite superior: {lim_sup:.2f}")
print(f"Número de outliers: {len(outliers)}")

# ==========================================
# OUTLIERS OSCUROS Y BRILLANTES
# ==========================================

outliers_inferiores = outliers[
    outliers["intensidad_media"] < lim_inf
].sort_values("intensidad_media")

outliers_superiores = outliers[
    outliers["intensidad_media"] > lim_sup
].sort_values(
    "intensidad_media",
    ascending=False
)

print("\n=== OUTLIERS MÁS OSCUROS ===")
print(
    outliers_inferiores[
        ["patientId",
         "intensidad_media",
         "porcentaje_negro"]
    ].head(10)
)

print("\n=== OUTLIERS MÁS BRILLANTES ===")
print(
    outliers_superiores[
        ["patientId",
         "intensidad_media",
         "porcentaje_negro"]
    ].head(10)
)

# ==========================================
# HISTOGRAMA
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    df_int["intensidad_media"],
    bins=50,
    edgecolor="black"
)

plt.axvline(
    lim_inf,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Límite inferior ({lim_inf:.2f})"
)

plt.axvline(
    lim_sup,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Límite superior ({lim_sup:.2f})"
)

plt.title(
    "Distribución de la intensidad media de las radiografías"
)

plt.xlabel("Intensidad media")
plt.ylabel("Número de imágenes")

plt.legend()
plt.grid(alpha=0.3)

plt.show()

# ==========================================
# BOXPLOT DE INTENSIDAD MEDIA
# ==========================================

plt.figure(figsize=(8, 6))

plt.boxplot(
    df_int["intensidad_media"],
    vert=True,
    patch_artist=True,
    boxprops=dict(facecolor="lightblue"),
    medianprops=dict(color="red", linewidth=2)
)

plt.axhline(
    lim_inf,
    color="orange",
    linestyle="--",
    linewidth=2,
    label=f"Límite inferior ({lim_inf:.2f})"
)

plt.axhline(
    lim_sup,
    color="orange",
    linestyle="--",
    linewidth=2,
    label=f"Límite superior ({lim_sup:.2f})"
)

plt.ylabel("Intensidad media")
plt.title("Boxplot de la intensidad media de las radiografías")

plt.legend()

plt.grid(alpha=0.3)

plt.show()
# ==========================================
# ANÁLISIS DE FONDO NEGRO
# ==========================================

media_dataset = (
    df_int["porcentaje_negro"].mean()
)

media_outliers_oscuros = (
    outliers_inferiores["porcentaje_negro"].mean()
)

print("\n=== ANÁLISIS DE FONDO NEGRO ===")

print(
    f"Fondo negro medio del dataset: "
    f"{media_dataset:.2f}%"
)

print(
    f"Fondo negro medio de los outliers oscuros: "
    f"{media_outliers_oscuros:.2f}%"
)

if media_outliers_oscuros > media_dataset * 1.5:

    print(
        "\nLos outliers oscuros presentan "
        "mucho más fondo negro que el conjunto "
        "general de imágenes."
    )

    print(
        "La baja intensidad media podría estar "
        "influida por el encuadre y no solo por "
        "las características radiológicas."
    )

else:

    print(
        "\nEl fondo negro no parece explicar "
        "por sí solo los outliers detectados."
    )
    # ==========================================
# INTERPRETACIÓN AUTOMÁTICA
# ==========================================

print("\n=== INTERPRETACIÓN AUTOMÁTICA ===")

porcentaje_outliers = (
    len(outliers) / len(df_int)
) * 100

print(
    f"Outliers detectados: {len(outliers)} "
    f"({porcentaje_outliers:.2f}% del dataset)"
)

fondo_dataset = (
    df_int["porcentaje_negro"].mean()
)

fondo_outliers = (
    outliers_inferiores["porcentaje_negro"].mean()
)

print(
    f"Fondo negro medio del dataset: "
    f"{fondo_dataset:.2f}%"
)

print(
    f"Fondo negro medio de los outliers oscuros: "
    f"{fondo_outliers:.2f}%"
)

if fondo_outliers > fondo_dataset * 1.5:

    print(
        "\nLos outliers oscuros presentan una "
        "cantidad significativamente mayor "
        "de fondo negro."
    )

    print(
        "Esto sugiere que parte de la reducción "
        "de intensidad media está influida por "
        "el encuadre de la imagen."
    )

    print(
        "Por tanto, los valores atípicos detectados "
        "no deben considerarse automáticamente "
        "errores de adquisición."
    )

else:

    print(
        "\nLos valores atípicos no parecen "
        "estar explicados únicamente por "
        "el fondo negro."
    )

    print(
        "Podrían estar relacionados con "
        "diferencias de exposición, contraste "
        "o condiciones de adquisición."
    )
    # ==========================================
# VISUALIZACIÓN DE OUTLIERS
# ==========================================

ejemplos = pd.concat([
    outliers_inferiores.head(4),
    outliers_superiores.head(4)
]).reset_index(drop=True)

n = len(ejemplos)

fig, axes = plt.subplots(
    2,
    4,
    figsize=(16, 8)
)

for ax, (_, row) in zip(
    axes.flat,
    ejemplos.iterrows()
):

    patient_id = row["patientId"]

    img = pydicom.dcmread(
        os.path.join(
            IMG_DIR,
            f"{patient_id}.dcm"
        )
    ).pixel_array

    tipo = (
        "Oscuro"
        if row["intensidad_media"] < lim_inf
        else "Brillante"
    )

    ax.imshow(
        img,
        cmap="gray"
    )

    ax.set_title(
        f"{tipo}\n"
        f"I={row['intensidad_media']:.1f}\n"
        f"N={row['porcentaje_negro']:.1f}%",
        fontsize=8
    )

    ax.axis("off")

# Ocultar subgráficos vacíos
for ax in axes.flat[n:]:
    ax.axis("off")

plt.suptitle(
    "Inspección visual de los valores atípicos",
    fontsize=14
)

plt.tight_layout()

plt.show()