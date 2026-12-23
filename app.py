"""Brain Tumor MRI classifier - Streamlit app.

Run locally:   streamlit run app.py
Needs `brain_tumor_cnn.pt` (made by the training notebook) next to this file,
or upload it from the sidebar.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, ImageOps

WEIGHTS = Path(__file__).parent / "brain_tumor_cnn.pt"


class CNN(nn.Module):
    """Same architecture as the training notebook."""

    def __init__(self, n_classes, widths=(32, 64, 128, 256)):
        super().__init__()
        blocks, in_ch = [], 1
        for w in widths:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_ch, w, 3, padding=1, bias=False),
                nn.BatchNorm2d(w),
                nn.ReLU(inplace=False)))
            in_ch = w
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(in_ch, n_classes)

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == len(self.blocks) - 1:
                maps = x
            x = self.pool(x)
        x = self.gap(x).flatten(1)
        return self.fc(self.drop(x)), maps


@st.cache_resource
def load_model(weights_bytes: bytes):
    ckpt = torch.load(io.BytesIO(weights_bytes), map_location="cpu", weights_only=True)
    model = CNN(len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, list(ckpt["classes"]), int(ckpt["img"])


def get_weights():
    if WEIGHTS.exists():
        return WEIGHTS.read_bytes()
    up = st.sidebar.file_uploader("Upload brain_tumor_cnn.pt", type=["pt"])
    return up.getvalue() if up else None


def predict(model, img_gray, size):
    """Return class probabilities and a Grad-CAM heatmap (values 0..1)."""
    x = torch.from_numpy(np.asarray(img_gray, dtype=np.float32) / 255.0)[None, None]
    logits, maps = model(x)
    k = int(logits.argmax(1))
    grads = torch.autograd.grad(logits[0, k], maps)[0]
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * maps).sum(dim=1, keepdim=True))
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)
    probs = F.softmax(logits, dim=1)[0].detach().numpy()
    return probs, cam[0, 0].detach().numpy()


def overlay(img_gray, cam, alpha=0.35):
    base = np.asarray(img_gray, dtype=np.float32) / 255.0
    rgb = np.stack([base] * 3, axis=-1)
    heat = colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * heat, 0, 1)


st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="wide")
st.title("🧠 Brain Tumor MRI Classifier")
st.warning("Educational demo only. This is not a medical device and must not be used for diagnosis.")

weights = get_weights()
if weights is None:
    st.info("Model weights not found. Upload `brain_tumor_cnn.pt` in the sidebar.")
    st.stop()

model, classes, IMG = load_model(weights)
show_cam = st.sidebar.checkbox("Show Grad-CAM heatmap", value=True)
st.sidebar.write("Classes:", ", ".join(classes))

file = st.file_uploader("Upload an MRI slice (JPG or PNG)", type=["jpg", "jpeg", "png"])
if file is None:
    st.stop()

img = ImageOps.pad(Image.open(file).convert("L"), (IMG, IMG))
probs, cam = predict(model, img, IMG)
top = int(probs.argmax())

left, mid, right = st.columns([1, 1, 1])
left.image(img, caption="Input (grayscale, resized)", use_container_width=True)
if show_cam:
    mid.image(overlay(img, cam), caption="Grad-CAM: regions that drove the prediction", use_container_width=True)
right.metric("Prediction", classes[top], f"{probs[top]:.1%} confidence")
if probs[top] < 0.6:
    right.caption("Low confidence: the model is unsure about this image.")
right.bar_chart(pd.DataFrame({"probability": probs}, index=classes))
