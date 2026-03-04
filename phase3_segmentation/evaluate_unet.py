import torch
import matplotlib.pyplot as plt
from dataset import LIDCSegmentationDataset
from unet_model import UNet
from config import *

def dice_score(pred, target, smooth=1):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)

dataset = LIDCSegmentationDataset(CT_IMAGE_DIR)
image, mask = dataset[1]

model = UNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

with torch.no_grad():
    pred = model(image.unsqueeze(0).to(DEVICE)).cpu().squeeze()

score = dice_score(pred, mask)
print("Dice Score:", score.item())

plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.title("CT Image")
plt.imshow(image.squeeze(), cmap="gray")

plt.subplot(1,3,2)
plt.title("Ground Truth Mask")
plt.imshow(mask.squeeze(), cmap="gray")

plt.subplot(1,3,3)
plt.title("Predicted Mask")
plt.imshow(pred.squeeze(), cmap="gray")

plt.show()
