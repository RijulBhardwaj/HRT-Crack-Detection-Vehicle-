"""Severity heuristic. NOT a validated engineering rating.

Rule (documented in the app and README): if crack probability < threshold -> "none".
Otherwise severity combines the model's confidence with how much of the image the Grad-CAM
attention covers (fraction of pixels with normalised CAM >= COVER_LEVEL):
    score = 0.5 * probability + 0.5 * coverage
    low < 0.60 <= medium < 0.75 <= high
Coverage is a proxy for crack extent, not a measured crack width or length.
"""
import numpy as np

COVER_LEVEL = 0.5
MEDIUM_AT, HIGH_AT = 0.60, 0.75
LEVELS = ["none", "low", "medium", "high"]


def coverage(cam: np.ndarray, level: float = COVER_LEVEL) -> float:
    return float((np.asarray(cam) >= level).mean())


def severity(prob: float, cov: float, threshold: float = 0.5) -> str:
    if prob < threshold:
        return "none"
    score = 0.5 * prob + 0.5 * cov
    if score >= HIGH_AT:
        return "high"
    if score >= MEDIUM_AT:
        return "medium"
    return "low"
