"""Severity heuristic: an UNCALIBRATED triage rule, not a measured metric.

Rule: crack probability < threshold -> "none". Otherwise grade by crack extent = fraction of the
cells of a 3x3 grid (each cell scored by the model on its own) with crack probability >= threshold:
    low: < 0.25 (1-2 of 9 cells), medium: 0.25 to < 0.50 (3-4 cells), high: >= 0.50 (5+ cells).
Cut-points were chosen by hand so the bundled crack sample (4 of 9 cells) lands in "medium"; they are not
validated against any engineering standard and say nothing about crack width or depth.
"""

import numpy as np
from PIL import Image

MEDIUM_AT, HIGH_AT = 0.25, 0.50
GRID = 3
COVER_LEVEL = 0.5
LEVELS = ["none", "low", "medium", "high"]


def coverage(cam: np.ndarray, level: float = COVER_LEVEL) -> float:
    """Share of pixels with normalised Grad-CAM >= level (shown for information, not used for severity)."""
    return float((np.asarray(cam) >= level).mean())


def grid_cells(img: Image.Image, n: int = GRID):
    w, h = img.size
    return [
        img.crop((i * w // n, j * h // n, (i + 1) * w // n, (j + 1) * h // n))
        for j in range(n)
        for i in range(n)
    ]


def grid_extent(img: Image.Image, model, threshold: float = 0.5) -> float:
    from .predict import predict_batch

    return float((predict_batch(grid_cells(img), model) >= threshold).mean())


def severity(prob: float, extent: float, threshold: float = 0.5) -> str:
    if prob < threshold:
        return "none"
    if extent >= HIGH_AT:
        return "high"
    if extent >= MEDIUM_AT:
        return "medium"
    return "low"
