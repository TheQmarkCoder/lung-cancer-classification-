import os
import cv2
import torch
from torch.utils.data import Dataset
from config import IMAGE_SIZE, MASK_FOLDER_NAME, MAX_SAMPLES

class LIDCSegmentationDataset(Dataset):
    def __init__(self, root_dir):
        self.image_paths = []
        self.mask_paths = []

        for patient in sorted(os.listdir(root_dir)):
            patient_path = os.path.join(root_dir, patient)
            if not os.path.isdir(patient_path):
                continue

            for nodule in sorted(os.listdir(patient_path)):
                nodule_path = os.path.join(patient_path, nodule)

                images_dir = os.path.join(nodule_path, "images")
                masks_dir = os.path.join(nodule_path, MASK_FOLDER_NAME)

                if not os.path.exists(images_dir) or not os.path.exists(masks_dir):
                    continue

                image_files = sorted(os.listdir(images_dir))
                for img_name in image_files:
                    img_path = os.path.join(images_dir, img_name)
                    mask_path = os.path.join(masks_dir, img_name)

                    if os.path.exists(mask_path):
                        self.image_paths.append(img_path)
                        self.mask_paths.append(mask_path)

        # ===== LIMIT DATASET SIZE (CRITICAL FIX) =====
        self.image_paths = self.image_paths[:MAX_SAMPLES]
        self.mask_paths = self.mask_paths[:MAX_SAMPLES]

        print(f"[INFO] Total samples loaded: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE)) / 255.0
        mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE)) / 255.0

        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return image, mask
