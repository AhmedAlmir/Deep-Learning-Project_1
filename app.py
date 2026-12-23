"""Brain Tumor MRI classifier - Streamlit app.

Run locally: streamlit run app.py
The checkpoint brain_tumor_cnn.pt must be next to this file.
Educational demo only; not for medical diagnosis.
"""
import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as ReportImage,
    Table, TableStyle, KeepTogether
)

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


def predict_with_gradcam(model, img_gray):
    """Return probabilities and Grad-CAM for the model's predicted class."""
    arr = np.asarray(img_gray, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr)[None, None]
    # Grad-CAM needs gradients even though this is inference.
    model.eval()
    with torch.enable_grad():
        logits, feature_maps = model(x)
        predicted_index = int(logits.argmax(dim=1).item())
        gradients = torch.autograd.grad(
            outputs=logits[0, predicted_index],
            inputs=feature_maps,
            retain_graph=False,
            create_graph=False,
        )[0]
        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((channel_weights * feature_maps).sum(dim=1, keepdim=True))
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(
            cam, size=img_gray.size[::-1], mode="bilinear", align_corners=False
        )
        heatmap = cam[0, 0].detach().cpu().numpy()

    probabilities = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
    return probabilities, heatmap


def overlay(img_gray, cam, alpha=0.38):
    base = np.asarray(img_gray, dtype=np.float32) / 255.0
    rgb = np.stack([base] * 3, axis=-1)
    heat = colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * heat, 0, 1)


def pil_to_png_bytes(image):
    """Convert a PIL image or RGB array into PNG bytes."""
    buffer = io.BytesIO()
    if isinstance(image, Image.Image):
        image.save(buffer, format="PNG")
    else:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255 if arr.max() <= 1 else arr, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(buffer, format="PNG")
    return buffer.getvalue()


def create_pdf_report(img_gray, cam_overlay, classes, probabilities):
    """Build a downloadable PDF report in memory."""
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Brain MRI AI Analysis Report",
        author="Brain Tumor MRI Classifier",
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"],
        fontName="Helvetica-Bold", fontSize=19, leading=23,
        textColor=colors.HexColor("#17324D"), alignment=TA_CENTER,
        spaceAfter=5 * mm,
    ))
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"],
        fontSize=8, leading=11, textColor=colors.HexColor("#555555"),
    ))

    top_index = int(np.argmax(probabilities))
    predicted_class = str(classes[top_index])
    confidence = float(probabilities[top_index])

    story = [
        Paragraph("Brain MRI – AI Analysis Report", styles["ReportTitle"]),
        Paragraph(
            f"Generated: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
            styles["SmallNote"],
        ),
        Spacer(1, 5 * mm),
        Paragraph("Model result", styles["Heading2"]),
    ]

    summary_data = [
        ["Predicted class", predicted_class],
        ["Model confidence", f"{confidence:.2%}"],
    ]
    summary = Table(summary_data, colWidths=[48 * mm, 110 * mm])
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF0F5")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#17324D")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5DF")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [summary, Spacer(1, 5 * mm)]

    story.append(Paragraph("Class probabilities", styles["Heading2"]))
    prob_rows = [["Class", "Model score"]]
    prob_rows.extend(
        [[str(name), f"{float(score):.2%}"]
         for name, score in sorted(zip(classes, probabilities), key=lambda x: -x[1])]
    )
    prob_table = Table(prob_rows, colWidths=[105 * mm, 53 * mm], repeatRows=1)
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5DF")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F5F7F9")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [prob_table, Spacer(1, 6 * mm)]

    story.append(Paragraph("MRI image and Grad-CAM visualization", styles["Heading2"]))
    original_bytes = pil_to_png_bytes(img_gray.convert("RGB"))
    overlay_bytes = pil_to_png_bytes(cam_overlay)
    image_width, image_height = 76 * mm, 76 * mm
    original = ReportImage(io.BytesIO(original_bytes), width=image_width, height=image_height)
    cam_image = ReportImage(io.BytesIO(overlay_bytes), width=image_width, height=image_height)
    image_table = Table(
        [[original, cam_image],
         [Paragraph("Original MRI input", styles["SmallNote"]),
          Paragraph("Grad-CAM overlay", styles["SmallNote"])]],
        colWidths=[80 * mm, 80 * mm],
    )
    image_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story += [image_table, Spacer(1, 5 * mm)]
    story.append(Paragraph(
        "<b>Important limitation:</b> This report is generated by an educational "
        "machine-learning demonstration. The predicted class and confidence score "
        "are model outputs, not a medical diagnosis. Grad-CAM is an approximate "
        "visual explanation of image regions that influenced the model; it does "
        "not confirm the presence, location, or boundaries of a tumor. Do not use "
        "this report to make medical decisions. Consult a qualified medical professional.",
        styles["SmallNote"],
    ))

    doc.build(story)
    return pdf_buffer.getvalue()


st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="wide")
st.title("🧠 Brain Tumor MRI Classifier")
st.caption("CNN-based educational project with Grad-CAM explainability and PDF reporting.")
st.warning(
    "Educational demo only. This is not a medical device and must not be used for diagnosis."
)

weights = get_weights()
if weights is None:
    st.info("Model weights not found. Upload `brain_tumor_cnn.pt` in the sidebar.")
    st.stop()

model, classes, IMG = load_model(weights)
st.sidebar.write("Classes:", ", ".join(classes))

uploaded_file = st.file_uploader(
    "Upload an MRI slice (JPG or PNG)", type=["jpg", "jpeg", "png"]
)
if uploaded_file is None:
    st.info("Upload an MRI image to run the model and generate an analysis report.")
    st.stop()

try:
    img = ImageOps.pad(Image.open(uploaded_file).convert("L"), (IMG, IMG))
except Exception as exc:
    st.error(f"Could not read the uploaded image: {exc}")
    st.stop()

probabilities, cam = predict_with_gradcam(model, img)
top = int(probabilities.argmax())
cam_image = overlay(img, cam)

st.subheader("Analysis result")
left, middle, right = st.columns([1, 1, 1])
left.image(img, caption="Original MRI input", use_container_width=True)
middle.image(cam_image, caption="Grad-CAM overlay", use_container_width=True)
right.metric("Predicted class", classes[top], f"{probabilities[top]:.1%} model confidence")
if probabilities[top] < 0.60:
    right.warning("Low model confidence. Treat this output with extra caution.")

st.subheader("Class probability scores")
st.bar_chart(pd.DataFrame({"Model score": probabilities}, index=classes))

st.divider()
st.subheader("Download analysis report")
st.write(
    "Generate a PDF containing the predicted class, model scores, original MRI, "
    "and Grad-CAM visualization."
)
try:
    pdf_bytes = create_pdf_report(img, cam_image, classes, probabilities)
    st.download_button(
        label="📄 Download PDF report",
        data=pdf_bytes,
        file_name="brain_tumor_ai_analysis_report.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
except Exception as exc:
    st.error(f"Could not generate the PDF report: {exc}")
