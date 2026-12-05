import os, hashlib
import pydicom
import pandas as pd
from sklearn.model_selection import train_test_split

# ================== CONFIGURACIÓN ==================
SEED = 42
PROP_TRAIN, PROP_VAL, PROP_TEST = 0.80, 0.10, 0.10   # 80-10-10
HACER_HASH = True   # comprobar imágenes idénticas (tarda unos minutos); False para ir rápido

DATA_DIR = "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"
LABELS_PATH = os.path.join(DATA_DIR, "stage_2_train_labels.csv")
IMG_DIR = os.path.join(DATA_DIR, "stage_2_train_images")
OUT_DIR = "/kaggle/working"
# ===================================================

# ---------- 1. Cargar y dejar UNA fila por paciente ----------
df_raw = pd.read_csv(LABELS_PATH)
df = df_raw.groupby("patientId")["Target"].max().reset_index()
print(f"Dataset original: {len(df)} pacientes | con neumonía: {(df.Target==1).sum()} "
      f"| sin neumonía: {(df.Target==0).sum()}")

# ---------- 2. Partición por paciente, estratificada (80-10-10) ----------
train_completo, temp = train_test_split(
    df, test_size=(PROP_VAL + PROP_TEST), stratify=df["Target"], random_state=SEED)
val, test = train_test_split(
    temp, test_size=PROP_TEST / (PROP_VAL + PROP_TEST), stratify=temp["Target"], random_state=SEED)

# ---------- 3. Balanceo por undersampling SOLO en train ----------
pos = train_completo[train_completo["Target"] == 1]
neg_todos = train_completo[train_completo["Target"] == 0]
neg = neg_todos.sample(n=len(pos), random_state=SEED)      # tantos negativos como positivos
descartados = neg_todos.drop(neg.index)
train = pd.concat([pos, neg]).sample(frac=1, random_state=SEED).reset_index(drop=True)

print(f"\nTrain completo: {len(train_completo)} -> train balanceado: {len(train)} "
      f"({len(pos)} con neumonía + {len(neg)} sin neumonía)")
print(f"Negativos descartados del train: {len(descartados)}")

conjuntos = {"train": train, "val": val, "test": test}
pares = [("train", "val"), ("train", "test"), ("val", "test")]

# ---------- 4. Guardar ----------
train.to_csv(f"{OUT_DIR}/train.csv", index=False)               # balanceado
val.to_csv(f"{OUT_DIR}/val.csv", index=False)                   # distribución real
test.to_csv(f"{OUT_DIR}/test.csv", index=False)                 # distribución real
train_completo.to_csv(f"{OUT_DIR}/train_completo.csv", index=False)
descartados.to_csv(f"{OUT_DIR}/train_descartados.csv", index=False)

# ==================== PRUEBA DE FUGA ====================
print("\n========== PRUEBA DE FUGA ==========")

# Prueba 1: pacientes repetidos dentro de cada conjunto y entre conjuntos
print("\nPRUEBA 1: pacientes repetidos")
for nombre, d in conjuntos.items():
    print(f"  {nombre}: {d['patientId'].duplicated().sum()} repetidos dentro del conjunto")
for a, b in pares:
    comunes = set(conjuntos[a]["patientId"]) & set(conjuntos[b]["patientId"])
    print(f"  {a}-{b}: {len(comunes)} pacientes en común")
    assert len(comunes) == 0, f"FUGA de pacientes entre {a} y {b}"

# Prueba 2: el train balanceado solo contiene pacientes del train original,
#           y los descartados no se han colado en val ni test
print("\nPRUEBA 2: coherencia del balanceo")
fuera = set(train["patientId"]) - set(train_completo["patientId"])
print(f"  pacientes del train balanceado que no estaban en el train original: {len(fuera)}")
assert len(fuera) == 0, "El train balanceado contiene pacientes ajenos"
en_val_test = set(descartados["patientId"]) & (set(val["patientId"]) | set(test["patientId"]))
print(f"  pacientes descartados que aparecen en val/test: {len(en_val_test)}")
assert len(en_val_test) == 0, "Hay descartados dentro de val/test"

# Prueba 3: tamaños y proporciones de clase
print("\nPRUEBA 3: tamaños y proporción de neumonía")
for nombre, d in conjuntos.items():
    print(f"  {nombre}: {len(d)} pacientes, {d['Target'].mean()*100:.1f}% con neumonía")

# Prueba 4: imágenes idénticas entre conjuntos (hash de píxeles)
if HACER_HASH:
    print("\nPRUEBA 4: imágenes idénticas entre conjuntos (tarda unos minutos)")
    def hash_img(pid):
        px = pydicom.dcmread(os.path.join(IMG_DIR, f"{pid}.dcm")).pixel_array
        return hashlib.md5(px.tobytes()).hexdigest()
    hashes = {n: {pid: hash_img(pid) for pid in d["patientId"]} for n, d in conjuntos.items()}
    for a, b in pares:
        comunes = set(hashes[a].values()) & set(hashes[b].values())
        print(f"  {a}-{b}: {len(comunes)} imágenes idénticas")
else:
    print("\nPRUEBA 4: omitida (HACER_HASH = False)")

print("\nPartición y prueba de fuga terminadas. CSV guardados en", OUT_DIR)