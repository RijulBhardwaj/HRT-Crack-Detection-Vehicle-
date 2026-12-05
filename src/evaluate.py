"""Evaluate on the held-out test split -> results/metrics.json + confusion_matrix.png."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from .data import Crack, load_split
from .model import CLASSES, eval_tf, load

if __name__ == "__main__":
    items = load_split()["test"]
    m, ys, ps = load(), [], []
    with torch.no_grad():
        for x, y in DataLoader(Crack(items, eval_tf), batch_size=128, num_workers=3):
            ps += m(x).argmax(1).tolist()
            ys += y.tolist()
    p, r, f, _ = precision_recall_fscore_support(ys, ps, average="binary")  # positive class = crack
    cm = confusion_matrix(ys, ps)
    res = {
        "test_images": len(ys),
        "accuracy": accuracy_score(ys, ps),
        "precision": p,
        "recall": r,
        "f1": f,
        "confusion_matrix [[TN,FP],[FN,TP]]": cm.tolist(),
    }
    json.dump(res, open("results/metrics.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="predicted",
        ylabel="true",
    )
    for (i, j), v in __import__("numpy").ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig("results/confusion_matrix.png", dpi=120)
