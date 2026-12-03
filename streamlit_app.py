"""Streamlit entry point for free hosting (Streamlit Community Cloud). Same model and Grad-CAM as app.py."""
import streamlit as st
from PIL import Image

from src.model import load
from src.predict import gradcam, predict


@st.cache_resource
def get_model():
    return load()


st.title("HRT surface-crack detector")
st.caption("MobileNetV3-Small trained on concrete crack images (METU, CC BY 4.0). Vision module of the HRT crack-detection vehicle project.")
f = st.file_uploader("Surface photo", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB")
    scores = predict(img, get_model())
    st.subheader(max(scores, key=scores.get))
    st.bar_chart(scores)
    st.image([img, gradcam(img, get_model())], caption=["Input", "Grad-CAM (where the model looks)"])
