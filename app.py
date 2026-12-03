"""Gradio demo (also the Hugging Face Spaces entry point)."""
import gradio as gr

from src.model import load
from src.predict import gradcam, predict

model = load()


def run(img):
    return predict(img, model), gradcam(img, model)


demo = gr.Interface(
    run, gr.Image(type="pil", label="Surface photo"),
    [gr.Label(num_top_classes=2, label="Prediction"), gr.Image(label="Grad-CAM (where the model looks)")],
    title="HRT surface-crack detector",
    description="MobileNetV3-Small trained on concrete crack images (METU, CC BY 4.0). Vision module of the HRT crack-detection vehicle project.",
)

if __name__ == "__main__":
    demo.launch()
