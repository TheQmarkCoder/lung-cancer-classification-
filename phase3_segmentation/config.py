

import torch

# ===== DATA PATH (MATCHES YOUR FOLDER STRUCTURE) =====
CT_IMAGE_DIR = r"D:\Hackathon\Girish final year\data\ct_images\LIDC-IDRI-slices"
MASK_FOLDER_NAME = "mask-0"

# ===== IMAGE SETTINGS =====
IMAGE_SIZE = 256
CHANNELS = 1

# ===== TRAINING SETTINGS (OPTIMIZED) =====
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EPOCHS = 6          # Reduced (college-safe, fast)

# ===== DATASET CONTROL =====
MAX_SAMPLES = 2000  # IMPORTANT: limits dataset size

# ===== DEVICE =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===== MODEL SAVE PATH =====
MODEL_PATH = "unet_model.pth"
