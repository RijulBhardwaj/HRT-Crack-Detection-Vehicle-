"""Measure the road-damage detector (and, for contrast, the concrete classifier) on a seeded random sample of the
RDD2022 held-out split from huggingface.co/datasets/dronefreak/RDD2022 (CC BY-SA 4.0, 15% slice of the public
RDD2022 labelled images; the detector's own training used the same export's train split).

    python tools/eval_road_damage.py --n 300 --seed 0   # writes results/road_damage_metrics.json
"""

import argparse
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src import roaddamage as rd

BASE = "https://huggingface.co/datasets/dronefreak/RDD2022/resolve/main/data/images/test"
ROOT = Path(__file__).resolve().parent.parent


def fetch(url: str, dest: Path):
    if not dest.exists():
        with urllib.request.urlopen(url, timeout=60) as r:  # nosec B310  (fixed https URL)
            dest.write_bytes(r.read())


def iou(a, b):
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def average_precision(preds, gts, n_gt, thr=0.5):
    """VOC all-point AP at IoU ``thr``. preds: [(img, score, box)], gts: {img: [box]}."""
    if n_gt == 0:
        return float("nan")
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for img, _, box in sorted(preds, key=lambda p: -p[1]):
        best, bj = 0.0, -1
        for j, g in enumerate(gts.get(img, [])):
            o = iou(box, g)
            if o > best:
                best, bj = o, j
        if best >= thr and not used[img][bj]:
            used[img][bj] = True
            tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt if len(tp) else np.array([])
    prec = ctp / np.maximum(ctp + cfp, 1e-9) if len(tp) else np.array([])
    mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=str(ROOT / "data" / "rdd_eval"))
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in (0, 1):
        m = cache / f"meta{s}.jsonl"
        fetch(f"{BASE}/shard_00{s}/metadata.jsonl", m)
        rows += [dict(json.loads(line), shard=s) for line in m.read_text().splitlines()]
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.n]
    with ThreadPoolExecutor(8) as ex:
        list(
            ex.map(
                lambda r: fetch(f"{BASE}/shard_00{r['shard']}/{r['file_name']}", cache / r["file_name"]), rows
            )
        )

    from src.model import load
    from src.predict import crack_probability

    sess, clf = rd.load_session(), load()
    preds = {c: [] for c in rd.CLASSES}
    gts = {c: {} for c in rd.CLASSES}
    n_gt = dict.fromkeys(rd.CLASSES, 0)
    has_dmg, det_dmg, clf_dmg = [], [], []
    for r in rows:
        img = Image.open(cache / r["file_name"]).convert("RGB")
        for (x, y, w, h), c in zip(r["objects"]["bbox"], r["objects"]["category"], strict=False):
            gts[c].setdefault(r["file_name"], []).append((x, y, x + w, y + h))
            n_gt[c] += 1
        dets = rd.detect(img, sess, conf=0.001)
        for d in dets:
            preds[d.label].append((r["file_name"], d.score, d.box))
        has_dmg.append(bool(r["objects"]["category"]))
        det_dmg.append(any(d.score >= 0.25 for d in dets))
        clf_dmg.append(crack_probability(img, clf) >= 0.5)
    aps = {c: average_precision(preds[c], gts[c], n_gt[c]) for c in rd.CLASSES}

    def cm(pred):
        y, p = np.array(has_dmg), np.array(pred)
        tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "accuracy": (tp + tn) / len(y),
        }

    out = {
        "source": "dronefreak/RDD2022 test split (random sample)",
        "images": len(rows),
        "seed": a.seed,
        "images_with_damage": int(sum(has_dmg)),
        "boxes_per_class": n_gt,
        "detector": {
            "AP50_per_class": aps,
            "mAP50": float(np.nanmean(list(aps.values()))),
            "image_level_conf0.25": cm(det_dmg),
        },
        "concrete_classifier_on_asphalt_image_level_p0.5": cm(clf_dmg),
    }
    (ROOT / "results" / "road_damage_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
