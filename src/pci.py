"""PCI-style condition index (0-100) for a photo or a road segment, from detected damage.

This is a transparent, UNCALIBRATED heuristic inspired by the ASTM D6433 Pavement Condition Index (deduct values,
100 minus total deduct, same rating bands). It is NOT a PCI: D6433 needs surveyed sample units, damage severity
levels and measured areas/lengths. Weights below were hand-set, not fitted to any agency's data.
"""

import numpy as np

# class -> (max deduct points, box-coverage fraction at which the deduct saturates)
DEDUCT = {
    "longitudinal_crack": (25.0, 0.10),
    "transverse_crack": (25.0, 0.10),
    "alligator_crack": (50.0, 0.25),
    "pothole": (50.0, 0.05),
}
SECOND_WEIGHT = 0.6  # 2nd, 3rd... largest deducts count 60% so that many mild issues do not zero a road
GRID = 64

BANDS = [
    (86, "Good"),
    (71, "Satisfactory"),
    (56, "Fair"),
    (41, "Poor"),
    (26, "Very poor"),
    (11, "Serious"),
    (0, "Failed"),
]
ACTIONS = {
    "Good": "none",
    "Satisfactory": "monitor",
    "Fair": "seal cracks / preventive",
    "Poor": "patch / localised repair",
    "Very poor": "major repair",
    "Serious": "reconstruct",
    "Failed": "reconstruct",
}


def coverage(dets, size) -> dict:
    """Fraction of the image covered by the union of boxes, per class (rasterised on a 64x64 grid)."""
    w, h = size
    out = {}
    for c in DEDUCT:
        m = np.zeros((GRID, GRID), bool)
        for d in dets:
            if d.label == c:
                x0, y0, x1, y1 = d.box
                m[
                    int(y0 / h * GRID) : int(np.ceil(y1 / h * GRID)),
                    int(x0 / w * GRID) : int(np.ceil(x1 / w * GRID)),
                ] = True
        out[c] = float(m.mean())
    return out


def condition_index(dets, size) -> float:
    cov = coverage(dets, size)
    deducts = sorted((mx * min(1.0, cov[c] / sat) for c, (mx, sat) in DEDUCT.items()), reverse=True)
    total = sum(d * (1.0 if i == 0 else SECOND_WEIGHT) for i, d in enumerate(deducts))
    return round(100.0 - min(100.0, total), 1)


def band(index: float) -> str:
    return next(name for lo, name in BANDS if index >= lo)


def priority(index: float, has_pothole: bool = False) -> str:
    """P1 urgent, P2 soon, P3 plan, P4 monitor, '-' no work. Any pothole is at least P2 (safety)."""
    b = band(index)
    p = {"Good": "-", "Satisfactory": "P4", "Fair": "P3", "Poor": "P2"}.get(b, "P1")
    if has_pothole and p in ("-", "P4", "P3"):
        p = "P2"
    return p


def action(index: float) -> str:
    return ACTIONS[band(index)]
