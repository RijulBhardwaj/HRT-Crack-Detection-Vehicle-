"""Build the bundled road-damage samples from RDD2022 images (CC BY-SA 4.0; credit in samples/README_road.md).
Run after tools/eval_road_damage.py has cached images in data/rdd_eval. GPS in the demo track is INVENTED."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src import roaddamage as rd

ROOT = Path(__file__).resolve().parent.parent
CACHE, OUT = ROOT / "data" / "rdd_eval", ROOT / "samples"


def main():
    sess = rd.load_session()
    cand = {}
    for s in (0, 1):
        for line in (CACHE / f"meta{s}.jsonl").read_text().splitlines():
            r = json.loads(line)
            p = CACHE / r["file_name"]
            if not p.exists() or r["country"] not in ("Japan", "United_States", "Czech", "Norway"):
                continue
            img = Image.open(p).convert("RGB")
            if min(img.size) < 400:
                continue
            gt = set(r["objects"]["category"])
            dets = [d for d in rd.detect(img, sess, 0.5)]
            hit = {d.label for d in dets}
            key = (
                "none"
                if not gt and not dets
                else next(
                    (
                        c
                        for c in ("pothole", "alligator_crack", "transverse_crack", "longitudinal_crack")
                        if c in gt and c in hit
                    ),
                    None,
                )
            )
            if key and key not in cand.setdefault(key, []):
                cand[key].append((p, r["file_name"]))
    pick = [
        cand["none"][0],
        cand["longitudinal_crack"][0],
        cand["alligator_crack"][0],
        cand["none"][1],
        cand["pothole"][0],
        cand["transverse_crack"][0],
        cand["alligator_crack"][1],
        cand["pothole"][1],
    ]
    for name, (p, _fn) in zip(
        ["clean", "longitudinal", "alligator", "clean2", "pothole", "transverse", "alligator2", "pothole2"],
        pick,
        strict=False,
    ):
        Image.open(p).convert("RGB").save(OUT / f"road_{name}.jpg", quality=88)
    size = 640
    vw = cv2.VideoWriter(str(OUT / "road_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (size, size))
    for p, _ in pick:
        frame = cv2.cvtColor(np.asarray(Image.open(p).convert("RGB").resize((size, size))), cv2.COLOR_RGB2BGR)
        for _ in range(10):
            vw.write(frame)
    vw.release()
    # invented ~600 m track, 1 point per 2 s, heading north-east in Pune-area coordinates
    pts = ["lat,lon,time"]
    for i in range(9):
        pts.append(f"{18.5204 + i * 0.0006:.6f},{73.8567 + i * 0.0004:.6f},2026-11-20T09:00:{i * 2:02d}Z")
    (OUT / "road_demo_track.csv").write_text("\n".join(pts) + "\n")
    print([fn for _, fn in pick])


if __name__ == "__main__":
    main()
