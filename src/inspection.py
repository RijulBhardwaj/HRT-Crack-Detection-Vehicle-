"""Batch inspection: score photos, read EXIF, assign severity, export CSV."""
import io
import zipfile

import pandas as pd
from PIL import Image, ImageOps

from .exif import read_exif
from .predict import crack_probability, gradcam_map, cam_to_size, overlay
from .severity import coverage, grid_extent, severity

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
THUMB = 96


def expand_uploads(files):
    """[(name, bytes)] from (name, bytes) pairs, unpacking zips and skipping non-images."""
    out = []
    for name, data in files:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for n in z.namelist():
                    if n.lower().endswith(IMG_EXT) and not n.startswith("__MACOSX") and not n.endswith("/"):
                        out.append((n, z.read(n)))
        elif name.lower().endswith(IMG_EXT):
            out.append((name, data))
    return out


def inspect_one(name: str, data: bytes, model, threshold: float = 0.5) -> dict:
    img = Image.open(io.BytesIO(data))
    ex = read_exif(img)
    img = ImageOps.exif_transpose(img).convert("RGB")
    prob = crack_probability(img, model)
    cam = gradcam_map(img, model)
    cov = coverage(cam)
    ext = grid_extent(img, model, threshold)
    thumb = overlay(img, cam).resize((THUMB, THUMB)) if prob >= threshold else img.resize((THUMB, THUMB))
    return {"file": name, "crack_probability": round(prob, 4), "heatmap_coverage": round(cov, 3),
            "crack_extent": round(ext, 3), "severity": severity(prob, ext, threshold), "lat": ex["lat"], "lon": ex["lon"],
            "time": ex["time"], "thumb": thumb}


def inspect_all(files, model, threshold: float = 0.5, progress=None) -> pd.DataFrame:
    files = expand_uploads(files)
    rows = []
    for i, (n, d) in enumerate(files):
        try:
            rows.append(inspect_one(n, d, model, threshold))
        except Exception as e:  # unreadable image: keep going, record it
            rows.append({"file": n, "crack_probability": None, "heatmap_coverage": None, "crack_extent": None,
                         "severity": f"error: {type(e).__name__}", "lat": None, "lon": None, "time": None, "thumb": None})
        if progress:
            progress((i + 1) / len(files))
    return pd.DataFrame(rows)


def to_csv(df: pd.DataFrame) -> bytes:
    return df.drop(columns=["thumb"], errors="ignore").to_csv(index=False).encode()
