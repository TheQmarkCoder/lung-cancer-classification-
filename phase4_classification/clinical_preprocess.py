import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ===== PATHS =====
CSV_PATH = "data/clinical_data/lung_cancer_examples.csv"
OUTPUT_X = "phase4_classification/clinical_features.npy"
OUTPUT_Y = "phase4_classification/clinical_labels.npy"

print("[INFO] Loading clinical dataset...")
df = pd.read_csv(CSV_PATH)

print("[INFO] Initial shape:", df.shape)
print("[INFO] Columns:", df.columns.tolist())

# ===== DROP NON-NUMERIC COLUMNS =====
df = df.drop(columns=["Name", "Surname"], errors="ignore")

# ===== SEPARATE FEATURES & LABEL =====
if "Result" not in df.columns:
    raise ValueError("❌ 'Result' column not found in dataset")

X = df.drop(columns=["Result"])
y = df["Result"].values

# ===== FEATURE SCALING =====
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===== SAVE OUTPUT =====
np.save(OUTPUT_X, X_scaled)
np.save(OUTPUT_Y, y)

print("[INFO] Clinical preprocessing completed successfully.")
print("[INFO] Clinical feature shape:", X_scaled.shape)
print("[INFO] Labels shape:", y.shape)
print("[INFO] Label distribution:", np.bincount(y))
