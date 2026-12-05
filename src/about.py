"""Real, labelled numbers for the About page, read from results/ (nothing hard-coded)."""

import json

from .paths import ROOT


def load_metrics() -> dict:
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    (tn, fp), (fn, tp) = m["confusion_matrix [[TN,FP],[FN,TP]]"]
    return {
        "n": m["test_images"],
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def load_train_log() -> dict:
    return json.loads((ROOT / "results" / "train_log.json").read_text())


def load_road_metrics() -> dict:
    return json.loads((ROOT / "results" / "road_damage_metrics.json").read_text())
