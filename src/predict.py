"""Classification and Grad-CAM.

python -m src.predict image.jpg [--cam out.png]
"""

import argparse

import numpy as np
import torch
from PIL import Image

from .model import CLASSES, eval_tf, load

CRACK = CLASSES.index("crack")


def crack_probability(img: Image.Image, model) -> float:
    with torch.no_grad():
        return float(model(eval_tf(img.convert("RGB"))[None]).softmax(1)[0, CRACK])


def predict(img: Image.Image, model=None) -> dict:
    """Class -> probability, summing to 1."""
    model = model or load()
    with torch.no_grad():
        p = model(eval_tf(img.convert("RGB"))[None]).softmax(1)[0]
    return {c: float(v) for c, v in zip(CLASSES, p, strict=False)}


def predict_batch(imgs, model, batch_size: int = 32) -> np.ndarray:
    """Crack probability for each PIL image, batched."""
    out = []
    imgs = list(imgs)
    for i in range(0, len(imgs), batch_size):
        x = torch.stack([eval_tf(im.convert("RGB")) for im in imgs[i : i + batch_size]])
        with torch.no_grad():
            out.append(model(x).softmax(1)[:, CRACK].numpy())
    return np.concatenate(out) if out else np.zeros(0)


def gradcam_map(img: Image.Image, model, target: int = CRACK) -> np.ndarray:
    """Grad-CAM on the last conv block. Returns a 2-D float array in [0, 1] (7x7 for a 224 input),
    normalised by its own maximum, so it shows *relative* attention, not absolute evidence."""
    store = {}
    h = model.features[-1].register_forward_hook(lambda m, i, o: store.update(a=o))
    try:
        with torch.enable_grad():
            out = model(eval_tf(img.convert("RGB"))[None])
            g = torch.autograd.grad(out[0, target], store["a"])[0]
    finally:
        h.remove()
    cam = torch.relu((g.mean((2, 3), keepdim=True) * store["a"]).sum(1))[0].detach()
    return (cam / (cam.max() + 1e-8)).numpy()


def cam_to_size(cam: np.ndarray, size) -> np.ndarray:
    """Bilinear upsample of a CAM to (width, height); values stay in [0, 1]."""
    im = Image.fromarray(cam.astype(np.float32), mode="F").resize(size, Image.BILINEAR)
    return np.clip(np.asarray(im), 0, 1)


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    import matplotlib

    img = img.convert("RGB")
    heat = (matplotlib.colormaps["jet"](cam_to_size(cam, img.size))[..., :3] * 255).astype(np.uint8)
    return Image.blend(img, Image.fromarray(heat), alpha)


def gradcam(img: Image.Image, model=None, target: int = CRACK) -> Image.Image:
    """The image with a Grad-CAM heat overlay."""
    model = model or load()
    return overlay(img, gradcam_map(img, model, target))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--cam")
    a = ap.parse_args()
    im = Image.open(a.image)
    print(predict(im))
    if a.cam:
        gradcam(im).save(a.cam)
