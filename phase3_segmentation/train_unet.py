import torch
from torch.utils.data import DataLoader
from dataset import LIDCSegmentationDataset
from unet_model import UNet
from config import *

def dice_loss(pred, target, smooth=1):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def main():
    # ===== LOAD DATASET =====
    dataset = LIDCSegmentationDataset(CT_IMAGE_DIR)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,      # multiprocessing
        pin_memory=True
    )

    # ===== MODEL =====
    model = UNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ===== TRAINING LOOP =====
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for images, masks in loader:
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            preds = model(images)
            loss = dice_loss(preds, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

    # ===== SAVE MODEL =====
    torch.save(model.state_dict(), MODEL_PATH)
    print("✅ U-Net model saved successfully")

# 🔴 THIS IS REQUIRED ON WINDOWS
if __name__ == "__main__":
    main()
