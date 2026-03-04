import streamlit as st
import numpy as np
import cv2
import torch
import sys
import os
from torchvision import models, transforms
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ================= PATH FIX =================
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
PHASE3_PATH = os.path.join(PROJECT_ROOT, "phase3_segmentation")
sys.path.insert(0, PHASE3_PATH)

from unet_model import UNet
from config import DEVICE

# ================= LOAD MODELS =================
@st.cache_resource
def load_unet():
    model = UNet().to(DEVICE)
    MODEL_PATH = os.path.join(PROJECT_ROOT, "phase3_segmentation", "unet_model.pth")

    model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

    model.eval()
    return model

@st.cache_resource
def load_resnet():
    resnet = models.resnet18(pretrained=True)
    resnet.fc = torch.nn.Identity()
    resnet.eval()
    return resnet

unet = load_unet()
resnet = load_resnet()

# ================= IMAGE TRANSFORM =================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

# ================= STREAMLIT UI =================
st.title("🫁 Lung Cancer Detection System")
st.write("Upload a CT image and enter clinical details")

uploaded_file = st.file_uploader("Upload CT Image", type=["png", "jpg", "jpeg"])

st.subheader("Clinical Data")
age = st.number_input("Age", 1, 100, 40)
smokes = st.number_input("Smoking Level", 0, 30, 0)
areaq = st.number_input("Air Quality Index", 1, 10, 5)
alcohol = st.number_input("Alcohol Consumption", 0, 10, 0)

# ================= PROCESS =================
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    ct_image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    st.image(ct_image, caption="Uploaded CT Image", width=250)

if st.button("Run Diagnosis"):

    # ===== PREPROCESS INPUT IMAGE =====
    img = cv2.resize(ct_image, (256, 256)) / 255.0

    img_tensor = (
        torch.tensor(img, dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(DEVICE)
    )

    # ===== SEGMENTATION =====
    with torch.no_grad():
        mask = unet(img_tensor).squeeze().cpu().numpy()

    # ===== ROBUST ROI EXTRACTION =====
    binary_mask = (mask > 0.3).astype(np.float32)

    # If mask is too small, fallback to original image
    if binary_mask.sum() < 50:
        roi = img
    else:
        roi = img * binary_mask

    st.image(roi, caption="Extracted ROI", width=250)

    # ===== IMAGE FEATURE EXTRACTION =====
    roi_uint8 = (roi * 255).astype(np.uint8)
    roi_tensor = transform(roi_uint8).unsqueeze(0)

    with torch.no_grad():
        img_features = resnet(roi_tensor).numpy()

    # ===== IMAGE MODEL (DEMO) =====
    img_model = LogisticRegression(max_iter=1000)
    img_model.fit(np.random.rand(20, 512), np.random.randint(0, 2, 20))
    img_prob = img_model.predict_proba(img_features)[0][1]

    # ===== CLINICAL MODEL =====
    clinical_features = np.array([[age, smokes, areaq, alcohol]])
    clin_model = RandomForestClassifier(n_estimators=50)
    clin_model.fit(np.random.rand(20, 4), np.random.randint(0, 2, 20))
    clin_prob = clin_model.predict_proba(clinical_features)[0][1]

    # ===== FUSION =====
    final_score = 0.6 * img_prob + 0.4 * clin_prob

    st.subheader("🧪 Diagnosis Result")

    if final_score > 0.5:
        st.error(f"⚠️ High Risk of Lung Cancer (Score: {final_score:.2f})")
    else:
        st.success(f"✅ Low Risk of Lung Cancer (Score: {final_score:.2f})")
