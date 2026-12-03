import matplotlib
matplotlib.use("Agg")   # sin pantalla, porque se ejecuta con !python
import matplotlib.pyplot as plt
import os
import cv2
import pydicom
import numpy as np
import pandas as pd
import torch
from torchvision.transforms import v2

SEED = 42
IMG_SIZE = 224

DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"
LABELS_PATH = os.path.join(DATA_DIR, "stage_2_train_labels.csv")
IMG_DIR = os.path.join(DATA_DIR, "stage_2_train_images")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
OUT_PATH = "/kaggle/working/normalizacion_224.png"


def leer_y_redimensionar_224(dcm_path, size=IMG_SIZE):
    """Lee un DICOM, corrige MONOCHROME1, pasa a uint8 [0, 255] y redimensiona a (size, size)."""
    dcm = pydicom.dcmread(dcm_path)
    img = dcm.pixel_array.astype(np.float32)

    if getattr(dcm, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = np.max(img) - img

    img = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)
    img_u8 = (img * 255).astype(np.uint8)
    return cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_AREA)


def normalizar_tensor_224(img_224, mode="scratch"):
    """Pasa una imagen (224, 224) a tensor (3, 224, 224) y normaliza ('scratch' o 'transfer')."""
    img_3ch = np.stack([img_224, img_224, img_224], axis=0)
    tensor = v2.ToDtype(torch.float32, scale=True)(torch.from_numpy(img_3ch))

    if mode == "scratch":
        return tensor
    if mode == "transfer":
        return v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)(tensor)
    raise ValueError("Usa mode='scratch' o mode='transfer'.")


def main():
    df = pd.read_csv(LABELS_PATH).drop_duplicates(subset=["patientId"]).reset_index(drop=True)
    fila = df.iloc[0]
    dcm_path = os.path.join(IMG_DIR, f"{fila['patientId']}.dcm")

    orig = pydicom.dcmread(dcm_path).pixel_array
    img_224 = leer_y_redimensionar_224(dcm_path)
    t_scratch = normalizar_tensor_224(img_224, mode="scratch")
    t_transfer = normalizar_tensor_224(img_224, mode="transfer")

    print("Original DICOM:", orig.shape, "-> Redimensionada:", img_224.shape)
    print("Tensor final:", tuple(t_scratch.shape))
    print(f"Normalizado [0, 1]:   min={t_scratch.min():.3f}, max={t_scratch.max():.3f}")
    print(f"Normalizado ImageNet: min={t_transfer.min():.3f}, max={t_transfer.max():.3f}")

    # ---------- Figura ----------
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    axes[0].imshow(orig, cmap="gray")
    axes[0].set_title(f"Original DICOM\n{orig.shape[1]}x{orig.shape[0]}")
    axes[1].imshow(img_224, cmap="gray")
    axes[1].set_title(f"Redimensionada\n{IMG_SIZE}x{IMG_SIZE}")
    for ax in axes[:2]:
        ax.axis("off")

    axes[2].hist(t_scratch[0].flatten().numpy(), bins=50, color="steelblue")
    axes[2].set_title("Normalizado [0, 1]\n(CNN desde cero)")
    axes[2].set_xlabel("Valor del píxel")
    axes[2].set_ylabel("Nº de píxeles")

    axes[3].hist(t_transfer[0].flatten().numpy(), bins=50, color="darkorange")
    axes[3].set_title("Normalizado ImageNet\n(ResNet50, canal 0)")
    axes[3].set_xlabel("Valor del píxel")

    plt.suptitle("Preprocesado: redimensionado y normalización", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Figura guardada en {OUT_PATH}")

if __name__ == "__main__":
    main()