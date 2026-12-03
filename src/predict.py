"""Classify an image; optionally write a Grad-CAM overlay.

    python -m src.predict image.jpg [--cam out.png]
"""
import argparse

import numpy as np
import torch
from PIL import Image

from .model import CLASSES, eval_tf, load


def predict(img: Image.Image, model=None) -> dict:
    model = model or load()
    with torch.no_grad():
        p = model(eval_tf(img.convert("RGB"))[None]).softmax(1)[0]
    return {c: float(v) for c, v in zip(CLASSES, p)}


def gradcam(img: Image.Image, model=None, target: int = 1) -> Image.Image:
    """Grad-CAM on the last conv block (features[-1]); returns the image with a heat overlay."""
    import matplotlib.cm as cm
    model = model or load()
    img = img.convert("RGB"); store = {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: store.update(a=o))
    x = eval_tf(img)[None]
    out = model(x)
    g = torch.autograd.grad(out[0, target], store["a"])[0]
    h1.remove()
    cam = torch.relu((g.mean((2, 3), keepdim=True) * store["a"]).sum(1))[0].detach()
    cam = (cam / (cam.max() + 1e-8)).numpy()
    heat = Image.fromarray((cm.jet(cam)[..., :3] * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    return Image.blend(img, heat, 0.4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--cam")
    a = ap.parse_args(); im = Image.open(a.image)
    print(predict(im))
    if a.cam:
        gradcam(im).save(a.cam)
