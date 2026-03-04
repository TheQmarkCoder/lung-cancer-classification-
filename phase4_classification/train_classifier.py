import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ===== LOAD IMAGE FEATURES =====
X_img = np.load("phase4_classification/image_features.npy")

# For demo purposes, generate pseudo labels
# (In real systems, labels come from radiologist annotation)
np.random.seed(42)
y_img = np.random.randint(0, 2, size=len(X_img))

print("[INFO] Image features shape:", X_img.shape)

# ===== IMAGE CLASSIFIER =====
X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
    X_img, y_img, test_size=0.2, random_state=42
)

img_clf = LogisticRegression(max_iter=1000)
img_clf.fit(X_train_i, y_train_i)

img_preds = img_clf.predict(X_test_i)
img_probs = img_clf.predict_proba(X_test_i)[:, 1]

print("\n[IMAGE MODEL RESULTS]")
print("Accuracy:", accuracy_score(y_test_i, img_preds))
print(classification_report(y_test_i, img_preds))

# ===== LOAD CLINICAL DATA =====
X_clin = np.load("phase4_classification/clinical_features.npy")
y_clin = np.load("phase4_classification/clinical_labels.npy")

print("\n[INFO] Clinical features shape:", X_clin.shape)

# ===== CLINICAL CLASSIFIER =====
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clin, y_clin, test_size=0.2, random_state=42
)

clin_clf = RandomForestClassifier(n_estimators=100, random_state=42)
clin_clf.fit(X_train_c, y_train_c)

clin_preds = clin_clf.predict(X_test_c)
clin_probs = clin_clf.predict_proba(X_test_c)[:, 1]

print("\n[CLINICAL MODEL RESULTS]")
print("Accuracy:", accuracy_score(y_test_c, clin_preds))
print(classification_report(y_test_c, clin_preds))

# ===== LATE FUSION DEMO =====
print("\n[FUSION DEMONSTRATION]")

min_len = min(len(img_probs), len(clin_probs))
fusion_score = 0.7 * img_probs[:min_len] + 0.3 * clin_probs[:min_len]
fusion_pred = (fusion_score > 0.5).astype(int)

print("Fusion sample predictions:", fusion_pred[:10])
