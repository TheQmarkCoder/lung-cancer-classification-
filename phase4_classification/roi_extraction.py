import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PHASE3_PATH = os.path.join(PROJECT_ROOT, "phase3_segmentation")

sys.path.insert(0, PHASE3_PATH)


import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from unet_model import UNet
from dataset import LIDCSegmentationDataset
from config import CT_IMAGE_DIR, DEVICE



# ===== OUTPUT DIRECTORY =====
OUTPUT_DIR = "phase4_classification/roi_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== LOAD TRAINED U-NET =====
model = UNet().to(DEVICE)
model.load_state_dict(torch.load("phase3_segmentation/unet_model.pth", map_location=DEVICE))
model.eval()

# ===== LOAD DATASET =====
dataset = LIDCSegmentationDataset(CT_IMAGE_DIR)

def extract_roi(image, mask):
    """
    image: (1, H, W)
    mask:  (1, H, W)
    """
    image = image.squeeze().cpu().numpy()
    mask = mask.squeeze().cpu().numpy()

    binary_mask = (mask > 0.5).astype(np.uint8)
    roi = image * binary_mask

    roi = (roi * 255).astype(np.uint8)
    return roi

# ===== ROI EXTRACTION LOOP =====
print("[INFO] Extracting ROI images...")

for idx in tqdm(range(len(dataset))):
    image, _ = dataset[idx]
    image_tensor = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_mask = model(image_tensor)

    roi = extract_roi(image_tensor, pred_mask)

    save_path = os.path.join(OUTPUT_DIR, f"roi_{idx}.png")
    cv2.imwrite(save_path, roi)

print(f"[INFO] ROI extraction completed. Saved in: {OUTPUT_DIR}")
