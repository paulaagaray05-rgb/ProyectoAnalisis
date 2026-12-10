import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Evita errores al ejecutar como script .py en Kaggle
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ==============================================================================
# 1. CONFIGURACIÓN DE RUTAS (Adaptadas a las salidas de cada compañero en Kaggle)
# ==============================================================================
# Si cargas los archivos desde un Kaggle Dataset compartido en lugar de
# /kaggle/working, cambia solo esta variable (ej: "/kaggle/input/mi-dataset")
BASE_DIR = "/kaggle/working"

EXPERIMENTOS = {
    "sin_gan": {
        "CNN Propia":   os.path.join(BASE_DIR, "cnn_sin_gan", "test_predictions.csv"),
        "ResNeXt-50":   os.path.join(BASE_DIR, "resnext_sin_gan_test_predictions.csv"),
        "Swin V2 Tiny": os.path.join(BASE_DIR, "resultados", "swinv2_sin_gan_test_preds.csv"),
    },
    "con_gan": {
        "CNN Propia":   os.path.join(BASE_DIR, "cnn_con_gan", "test_predictions.csv"),
        "ResNeXt-50":   os.path.join(BASE_DIR, "resnext_con_gan_test_predictions.csv"),
        "Swin V2 Tiny": os.path.join(BASE_DIR, "resultados", "swinv2_con_gan_test_preds.csv"),
    },
}

OUTPUT_BASE_DIR = "/kaggle/working/evaluacion_final"
UMBRAL = 0.5
SEED = 42


def bootstrap_roc_auc(y_true, y_prob, n_bootstraps=1000, seed=SEED):
    """Calcula el intervalo de confianza al 95% del ROC-AUC mediante Bootstrap."""
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def cargar_y_validar_predicciones(modelos_dict):
    """Carga los CSV, ordena por patientId y verifica que todos evalúan el mismo Test."""
    datos = {}
    ref_ids = None
    ref_y = None

    for nombre, ruta in modelos_dict.items():
        if not os.path.exists(ruta):
            print(f"[AVISO] No se encuentra '{ruta}'. Se omitirá '{nombre}' por ahora.")
            continue

        df = pd.read_csv(ruta)
        columnas_req = {"patientId", "y_true", "y_prob"}
        if not columnas_req.issubset(df.columns):
            raise ValueError(
                f"El archivo '{ruta}' tiene columnas {list(df.columns)}, "
                f"pero se esperaban: {sorted(columnas_req)}"
            )

        # Ordenar por patientId para garantizar alineación exacta fila a fila
        df = df.sort_values("patientId").reset_index(drop=True)

        if ref_ids is None:
            ref_ids = df["patientId"].values
            ref_y = df["y_true"].values
        else:
            assert np.array_equal(ref_ids, df["patientId"].values), (
                f"ERROR: Los patientId de '{nombre}' no coinciden con los del resto."
            )
            assert np.array_equal(ref_y, df["y_true"].values), (
                f"ERROR: Las etiquetas y_true de '{nombre}' no coinciden con las del resto."
            )

        datos[nombre] = df

    if not datos:
        raise FileNotFoundError("No se ha encontrado ningún CSV de predicciones válido.")

    return datos


def calcular_metricas(datos, umbral=UMBRAL):
    """Calcula todas las métricas clínicas y estadísticas para cada modelo."""
    filas = []

    for nombre, df in datos.items():
        y_true = df["y_true"].values.astype(int)
        y_prob = df["y_prob"].values.astype(float)
        y_pred = (y_prob >= umbral).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        roc_auc = roc_auc_score(y_true, y_prob)
        ci_low, ci_high = bootstrap_roc_auc(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)

        sensibilidad = recall_score(y_true, y_pred)
        especificidad = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        filas.append({
            "Modelo": nombre,
            "ROC-AUC": round(roc_auc, 4),
            "ROC-AUC (IC 95%)": f"{roc_auc:.3f} [{ci_low:.3f}-{ci_high:.3f}]",
            "PR-AUC": round(pr_auc, 4),
            "Sensibilidad (Recall)": round(sensibilidad, 4),
            "Especificidad": round(especificidad, 4),
            "Precisión (VPP)": round(precision, 4),
            "F1-Score": round(f1, 4),
            "Accuracy": round(acc, 4),
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
        })

    return pd.DataFrame(filas)


def graficar_curvas_roc_pr(datos, output_dir, titulo_sufijo=""):
    """Genera las curvas ROC y Precision-Recall superpuestas de todos los modelos."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colores = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    # --- Subplot 1: Curva ROC ---
    ax_roc = axes[0]
    for (nombre, df), color in zip(datos.items(), colores):
        y_true = df["y_true"].values
        y_prob = df["y_prob"].values
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        ax_roc.plot(fpr, tpr, lw=2.2, color=color, label=f"{nombre} (AUC = {auc_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Azar (AUC = 0.500)")
    ax_roc.set_title(f"Curvas ROC Comparativas {titulo_sufijo}", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)", fontsize=10)
    ax_roc.set_ylabel("Tasa de Verdaderos Positivos (Sensibilidad)", fontsize=10)
    ax_roc.legend(loc="lower right", frameon=True)
    ax_roc.grid(alpha=0.3)

    # --- Subplot 2: Curva Precision-Recall ---
    ax_pr = axes[1]
    prevalencia = next(iter(datos.values()))["y_true"].mean()

    for (nombre, df), color in zip(datos.items(), colores):
        y_true = df["y_true"].values
        y_prob = df["y_prob"].values
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap_val = average_precision_score(y_true, y_prob)
        ax_pr.plot(rec, prec, lw=2.2, color=color, label=f"{nombre} (PR-AUC = {ap_val:.3f})")

    ax_pr.axhline(prevalencia, linestyle="--", color="gray", lw=1.2, label=f"Azar ({prevalencia:.2f})")
    ax_pr.set_title(f"Curvas Precision-Recall {titulo_sufijo}", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Sensibilidad (Recall)", fontsize=10)
    ax_pr.set_ylabel("Precisión (Valor Predictivo Positivo)", fontsize=10)
    ax_pr.legend(loc="lower left", frameon=True)
    ax_pr.grid(alpha=0.3)

    plt.tight_layout()
    ruta_fig = os.path.join(output_dir, "curvas_roc_pr_comparativa.png")
    plt.savefig(ruta_fig, dpi=300)
    plt.close()
    print(f"Gráfica ROC/PR guardada en: {ruta_fig}")


def graficar_matrices_confusion(datos, output_dir, umbral=UMBRAL, titulo_sufijo=""):
    """Genera las matrices de confusión lado a lado con conteo absoluto y porcentaje."""
    n_modelos = len(datos)
    fig, axes = plt.subplots(1, n_modelos, figsize=(5 * n_modelos, 4.5))
    if n_modelos == 1:
        axes = [axes]

    etiquetas = ["No Neumonía (0)", "Neumonía (1)"]

    for ax, (nombre, df) in zip(axes, datos.items()):
        y_true = df["y_true"].values.astype(int)
        y_pred = (df["y_prob"].values >= umbral).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

        ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        ax.set_title(f"{nombre} {titulo_sufijo}\n(Umbral = {umbral})", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(etiquetas, fontsize=9)
        ax.set_yticklabels(etiquetas, fontsize=9)
        ax.set_xlabel("Predicción del modelo", fontsize=10)
        ax.set_ylabel("Diagnóstico real", fontsize=10)

        for i in range(2):
            for j in range(2):
                color_texto = "white" if cm_pct[i, j] > 55 else "black"
                ax.text(
                    j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                    ha="center", va="center", color=color_texto,
                    fontsize=11, fontweight="bold"
                )

    plt.tight_layout()
    ruta_fig = os.path.join(output_dir, "matrices_confusion_comparativa.png")
    plt.savefig(ruta_fig, dpi=300)
    plt.close()
    print(f"Matrices de confusión guardadas en: {ruta_fig}")


def main():
    for nombre_exp, modelos_dict in EXPERIMENTOS.items():
        etiqueta_titulo = "(Sin GAN)" if nombre_exp == "sin_gan" else "(Con GAN)"
        print(f"\n{'='*65}")
        print(f" EVALUANDO EXPERIMENTO: {nombre_exp.upper()}")
        print(f"{'='*65}")

        try:
            datos = cargar_y_validar_predicciones(modelos_dict)
        except FileNotFoundError:
            print(f"[INFO] Todavía no hay CSVs para '{nombre_exp}'. Se salta por ahora.")
            continue

        output_dir = os.path.join(OUTPUT_BASE_DIR, nombre_exp)
        os.makedirs(output_dir, exist_ok=True)

        # 1. Tabla de métricas
        df_metricas = calcular_metricas(datos, umbral=UMBRAL)
        print(df_metricas.to_string(index=False))

        ruta_csv = os.path.join(output_dir, f"tabla_metricas_{nombre_exp}.csv")
        df_metricas.to_csv(ruta_csv, index=False)
        print(f"\nTabla guardada en: {ruta_csv}")

        # 2. Gráficas
        graficar_curvas_roc_pr(datos, output_dir, titulo_sufijo=etiqueta_titulo)
        graficar_matrices_confusion(datos, output_dir, umbral=UMBRAL, titulo_sufijo=etiqueta_titulo)


if __name__ == "__main__":
    main()