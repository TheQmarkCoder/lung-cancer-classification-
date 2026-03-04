import os
import sys
import cv2
import torch
import numpy as np
from tqdm import tqdm
from torchvision import models, transforms

# ===== PATH FIX (BRUTE-FORCE, WORKS) =====
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# ===== PATHS =====
ROI_DIR = "phase4_classification/roi_images"
OUTPUT_FEATURES = "phase4_classification/image_features.npy"

# ===== DEVICE =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("[INFO] Using device:", DEVICE)

# ===== LOAD PRETRAINED RESNET18 =====
resnet = models.resnet18(pretrained=True)
resnet.fc = torch.nn.Identity()   # remove classification layer
resnet = resnet.to(DEVICE)
resnet.eval()

# ===== IMAGE TRANSFORM =====
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),  # convert 1→3 channel
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ===== FEATURE EXTRACTION =====
features = []

roi_files = sorted(os.listdir(ROI_DIR))
print(f"[INFO] Extracting features from {len(roi_files)} ROI images...")

with torch.no_grad():
    for fname in tqdm(roi_files):
        img_path = os.path.join(ROI_DIR, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = transform(img).unsqueeze(0).to(DEVICE)
        feat = resnet(img)
        features.append(feat.cpu().numpy().squeeze())

# ===== SAVE FEATURES =====
features = np.array(features)
np.save(OUTPUT_FEATURES, features)

print("[INFO] Feature extraction completed.")
print("[INFO] Feature shape:", features.shape)
print(f"[INFO] Saved to {OUTPUT_FEATURES}")
