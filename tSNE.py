import os
import json
import base64
from html import escape

import cv2
import pydicom
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# 1. CONFIGURACIÓN (Ajusta VARIANTE a "sin_gan" o "con_gan")
# ==============================================================================
SEED = 42
VARIANTE = "sin_gan"  # Cambia a "con_gan" para generar la segunda comparativa
UMBRAL = 0.5
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"
IMG_DIR = os.path.join(DATA_DIR, "stage_2_train_images")
BASE_DIR = "/kaggle/working"  # Cambia a "/kaggle/input/<tu-dataset>" si usas un Dataset privado
OUTPUT_DIR = os.path.join("/kaggle/working/evaluacion_final", VARIANTE)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Rutas exactas de pesos y predicciones de tus compañeros
MODELOS_CONFIG = {
    "ResNeXt-50": {
        "arch": "resnext50",
        "img_size": 224,
        "weights": os.path.join(BASE_DIR, f"resnext_{VARIANTE}_best.pt"),
        "preds_csv": os.path.join(BASE_DIR, f"resnext_{VARIANTE}_test_predictions.csv"),
    },
    "Swin V2 Tiny": {
        "arch": "swin_v2_t",
        "img_size": 256,  # Pon 224 si Persona 3 entrenó Swin V2 a 224x224
        "weights": os.path.join(BASE_DIR, "resultados", f"swinv2_{VARIANTE}_best.pth"),
        "preds_csv": os.path.join(BASE_DIR, "resultados", f"swinv2_{VARIANTE}_test_preds.csv"),
    },
}

CLASS_NAMES = ["No Neumonía", "Neumonía"]
CLASS_PALETTE = ["#2a78d6", "#e34948"]  # Azul = No Neumonía, Rojo = Neumonía


# ==============================================================================
# 2. LECTURA DICOM + CLAHE Y DATASET
# ==============================================================================
def leer_dicom_clahe(patient_id, aplicar_clahe=True):
    """Lee un DICOM, corrige MONOCHROME1 si existe, aplica CLAHE y devuelve uint8 [0-255]."""
    path = os.path.join(IMG_DIR, f"{patient_id}.dcm")
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)

    # Normalizar a [0, 255]
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
    img = arr.astype(np.uint8)

    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        img = 255 - img

    if aplicar_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

    return img


class RSNATestDataset(Dataset):
    def __init__(self, patient_ids, targets, img_size=224, aplicar_clahe=True):
        self.patient_ids = list(patient_ids)
        self.targets = list(targets)
        self.aplicar_clahe = aplicar_clahe
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        img_gray = leer_dicom_clahe(self.patient_ids[idx], self.aplicar_clahe)
        img_rgb = np.stack([img_gray] * 3, axis=-1)
        tensor = self.transform(img_rgb)
        return tensor, int(self.targets[idx])


def dicom_to_base64(patient_id, size=180):
    """Convierte la radiografía a miniatura JPEG en base64 para el tooltip interactivo."""
    img_gray = leer_dicom_clahe(patient_id, aplicar_clahe=True)
    resized = cv2.resize(img_gray, (size, size), interpolation=cv2.INTER_AREA)
    _, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 65])
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


# ==============================================================================
# 3. CARGA DE MODELOS Y EXTRACCIÓN DE EMBEDDINGS (PENÚLTIMA CAPA)
# ==============================================================================
def cargar_modelo(arch, weights_path):
    """Instancia ResNeXt-50 o Swin V2 Tiny y carga los pesos detectando 1 o 2 salidas."""
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)

    # Extraer state_dict si el archivo guarda un diccionario con metadatos
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint:
                state_dict = checkpoint[key]
                break
        else:
            state_dict = checkpoint
    else:
        return checkpoint  # Por si se guardó el objeto nn.Module completo

    # Limpiar prefijo 'module.' si se entrenó con DataParallel
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    if arch == "resnext50":
        model = models.resnext50_32x4d(weights=None)
        num_out = state_dict["fc.weight"].shape[0] if "fc.weight" in state_dict else 1
        model.fc = nn.Linear(model.fc.in_features, num_out)
    elif arch == "swin_v2_t":
        model = models.swin_v2_t(weights=None)
        num_out = state_dict["head.weight"].shape[0] if "head.weight" in state_dict else 1
        model.head = nn.Linear(model.head.in_features, num_out)
    else:
        raise ValueError(f"Arquitectura no soportada: {arch}")

    model.load_state_dict(state_dict, strict=True)
    return model


def extract_trained_features(model, loader):
    """Extrae los vectores de características justo antes de la capa clasificadora final."""
    batches = []

    def save_features(module, inputs):
        batches.append(inputs[0].detach().cpu())

    # Compatible con ResNeXt (fc), Swin V2 (head) y otras CNNs (classifier)
    if hasattr(model, "fc"):
        final_layer = model.fc
    elif hasattr(model, "head"):
        final_layer = model.head
    elif hasattr(model, "classifier"):
        final_layer = model.classifier
    else:
        raise AttributeError("No se encontró la capa final (fc / head / classifier).")

    handle = final_layer.register_forward_pre_hook(save_features)
    model.to(DEVICE).eval()

    with torch.inference_mode():
        for images, _ in loader:
            model(images.to(DEVICE))

    handle.remove()
    model.cpu()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return torch.cat(batches).numpy()


def compute_tsne(features):
    """Normaliza, aplica PCA (<=50 comps) y proyecta a 2D con t-SNE."""
    scaled = StandardScaler().fit_transform(features)
    n_components = min(50, scaled.shape[0] - 1, scaled.shape[1])
    reduced = PCA(n_components=n_components, random_state=SEED).fit_transform(scaled)
    perplexity = min(30, max(5, (len(reduced) - 1) // 3))
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=SEED,
    ).fit_transform(reduced)


# ==============================================================================
# 4. GENERACIÓN DE GRÁFICO INTERACTIVO (HTML) + VERSIÓN ESTÁTICA (PNG)
# ==============================================================================
def guardar_tsne_estatico(trained_tsne, results, test_targets, output_path):
    """Guarda un PNG limpio en alta resolución para incluir en la memoria PDF."""
    model_names = list(trained_tsne.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(6.2 * len(model_names), 5.5))
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        points = trained_tsne[name]
        acc = results[name]["accuracy"]
        for cls_idx, (cls_name, color) in enumerate(zip(CLASS_NAMES, CLASS_PALETTE)):
            mask = (test_targets == cls_idx)
            ax.scatter(
                points[mask, 0], points[mask, 1],
                c=color, label=f"{cls_name} ({mask.sum()})",
                s=18, alpha=0.75, edgecolors="white", linewidths=0.3
            )
        ax.set_title(f"{name} — {VARIANTE.upper()}\n(Accuracy Test: {acc:.1%})", fontsize=11, fontweight="bold")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Gráfica estática PNG guardada en: {output_path}")


def generar_html_interactivo(trained_tsne, results, test_targets, test_cases, test_images, output_html):
    """Genera el HTML interactivo de Plotly con vista previa de la radiografía al pasar el ratón."""
    model_names = list(trained_tsne.keys())
    fig = make_subplots(
        rows=1,
        cols=len(model_names),
        horizontal_spacing=0.06,
        subplot_titles=[f"{name} (accuracy {results[name]['accuracy']:.1%})" for name in model_names],
    )

    for column, name in enumerate(model_names, start=1):
        points = trained_tsne[name]
        preds_bin = results[name]["predictions"]
        probs = results[name]["probs"]

        for cls_idx, (cls_name, color) in enumerate(zip(CLASS_NAMES, CLASS_PALETTE)):
            indices = np.where(test_targets == cls_idx)[0]
            fig.add_trace(
                go.Scatter(
                    x=points[indices, 0].tolist(),
                    y=points[indices, 1].tolist(),
                    mode="markers",
                    name=f"{cls_name} ({len(indices)})",
                    legendgroup=cls_name,
                    showlegend=(column == 1),
                    marker=dict(color=color, size=7, opacity=0.82, line=dict(color="#fcfcfb", width=0.5)),
                    customdata=[
                        [
                            int(i),
                            name,
                            cls_name,
                            f"{CLASS_NAMES[preds_bin[i]]} (p={probs[i]:.2f})",
                            "acierto" if preds_bin[i] == cls_idx else "error",
                            test_cases[i],
                        ]
                        for i in indices
                    ],
                    hoverinfo="none",
                ),
                row=1,
                col=column,
            )

    fig.update_xaxes(title_text="t-SNE 1", showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(title_text="t-SNE 2", showticklabels=False, showgrid=False, zeroline=False)
    fig.update_layout(
        title=f"t-SNE de redes preentrenadas en Test ({VARIANTE.replace('_', ' ').upper()})",
        template="plotly_white",
        height=620,
        hovermode="closest",
        legend=dict(
            title="Diagnóstico real (Test)",
            itemsizing="constant",
            bordercolor="#c9c7c1",
            borderwidth=1,
            x=1.02,
            y=0.5,
        ),
        margin=dict(l=45, r=20, t=80, b=50),
    )

    hover_script = """
    const images = __IMAGES__;
    const plot = document.getElementById("{plot_id}");
    const card = document.createElement("div");
    const picture = document.createElement("img");
    const details = document.createElement("div");
    const hint = document.createElement("div");
    let pinned = false;

    card.style.cssText = "position:fixed;display:none;z-index:1000;width:220px;padding:8px;background:#fff;color:#222;border:1px solid #c9c7c1;border-radius:8px;box-shadow:0 4px 14px rgba(0,0,0,.25);font:13px system-ui,sans-serif;pointer-events:none;";
    picture.width = 220;
    picture.height = 220;
    picture.style.cssText = "display:block;border-radius:4px;background:#000;";
    details.style.cssText = "margin-top:6px;line-height:1.35;white-space:pre-line;overflow-wrap:anywhere;";
    hint.style.cssText = "margin-top:5px;font-size:11px;color:#666;";
    card.append(picture, details, hint);
    document.body.appendChild(card);

    function placeCard(mouse) {
        const margin = 14;
        const width = card.offsetWidth;
        const height = card.offsetHeight;
        const fitsRight = mouse.clientX + margin + width <= window.innerWidth;
        const left = fitsRight ? mouse.clientX + margin : mouse.clientX - width - margin;
        const top = Math.min(mouse.clientY + margin, window.innerHeight - height - 4);
        card.style.left = Math.max(4, left) + "px";
        card.style.top = Math.max(4, top) + "px";
    }

    function showCard(event) {
        const [index, model, real, predicted, status, caseName] = event.points[0].customdata;
        picture.src = images[index];
        details.textContent = `${model}\\nReal: ${real}\\nPredicción: ${predicted} (${status})\\nID: ${caseName.slice(0, 14)}...`;
        hint.textContent = pinned ? "Haz clic en la tarjeta para cerrarla" : "Haz clic en el punto para fijarla";
        card.style.pointerEvents = pinned ? "auto" : "none";
        card.style.display = "block";
        placeCard(event.event || { clientX: 20, clientY: 20 });
    }

    plot.on("plotly_hover", (event) => { if (!pinned) showCard(event); });
    plot.on("plotly_unhover", () => { if (!pinned) card.style.display = "none"; });
    plot.on("plotly_click", (event) => { pinned = true; showCard(event); });
    card.addEventListener("click", () => {
        pinned = false;
        card.style.pointerEvents = "none";
        card.style.display = "none";
    });
    """

    plot_html = fig.to_html(
        full_html=True,
        include_plotlyjs=True,
        default_width="100%",
        default_height="620px",
        config={"displaylogo": False, "responsive": True},
        post_script=hover_script.replace("__IMAGES__", json.dumps(test_images)),
    )

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(plot_html)
    print(f"Gráfica interactiva HTML guardada en: {output_html}")
    return plot_html


# ==============================================================================
# 5. FLUJO PRINCIPAL
# ==============================================================================
def main():
    trained_tsne = {}
    results = {}
    ref_ids = None
    ref_targets = None

    for name, cfg in MODELOS_CONFIG.items():
        if not os.path.exists(cfg["weights"]) or not os.path.exists(cfg["preds_csv"]):
            print(f"[AVISO] Faltan pesos o CSV para '{name}' ({VARIANTE}). Se omite.")
            continue

        # 1. Leer predicciones ordenadas por patientId para garantizar alineación
        df_preds = pd.read_csv(cfg["preds_csv"]).sort_values("patientId").reset_index(drop=True)
        ids = df_preds["patientId"].astype(str).tolist()
        y_true = df_preds["y_true"].values.astype(int)
        y_prob = df_preds["y_prob"].values.astype(float)
        y_pred = (y_prob >= UMBRAL).astype(int)

        if ref_ids is None:
            ref_ids = ids
            ref_targets = y_true
        else:
            assert ids == ref_ids, f"ERROR: Los patientId de '{name}' no coinciden."

        results[name] = {
            "predictions": y_pred,
            "probs": y_prob,
            "accuracy": accuracy_score(y_true, y_pred),
        }

        # 2. Extraer embeddings de la penúltima capa y calcular t-SNE
        print(f"Extrayendo características y calculando t-SNE para {name} ({VARIANTE})...")
        dataset = RSNATestDataset(ids, y_true, img_size=cfg["img_size"], aplicar_clahe=True)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        model = cargar_modelo(cfg["arch"], cfg["weights"])
        feats = extract_trained_features(model, loader)
        trained_tsne[name] = compute_tsne(feats)

    if not trained_tsne:
        raise FileNotFoundError(f"No se encontró ningún modelo válido para '{VARIANTE}'.")

    print(f"Codificando {len(ref_ids)} miniaturas DICOM en base64 para el tooltip...")
    test_images = [dicom_to_base64(pid) for pid in ref_ids]

    # Guardar versión estática (para la memoria) e interactiva (para Kaggle/defensa)
    ruta_png = os.path.join(OUTPUT_DIR, f"tsne_{VARIANTE}.png")
    ruta_html = os.path.join(OUTPUT_DIR, f"tsne_{VARIANTE}_interactivo.html")

    guardar_tsne_estatico(trained_tsne, results, ref_targets, ruta_png)
    generar_html_interactivo(trained_tsne, results, ref_targets, ref_ids, test_images, ruta_html)


if __name__ == "__main__":
    main()