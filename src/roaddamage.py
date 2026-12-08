"""Asphalt road-damage detector: RF-DETR Nano fine-tuned on RDD2022 (Apache-2.0), run with onnxruntime.

Weights: ``dronefreak/rdd2022-rfdetr-nano`` on huggingface.co, exported to ONNX by
``tools/export_road_damage.py`` (weight-only fp16, compute in fp32). No torch needed at run time for this module.
Classes follow the CRDDC2022 taxonomy: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .paths import ROOT

WEIGHTS = ROOT / "weights" / "rdd2022_rfdetr_nano_fp16.onnx"
SIZE = 384
CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
CODES = {"longitudinal_crack": "D00", "transverse_crack": "D10", "alligator_crack": "D20", "pothole": "D40"}
COLORS = {
    "longitudinal_crack": (255, 200, 0),
    "transverse_crack": (0, 170, 255),
    "alligator_crack": (255, 60, 60),
    "pothole": (200, 0, 255),
}
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple  # (x0, y0, x1, y1) in pixels of the input image

    @property
    def code(self) -> str:
        return CODES[self.label]

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


def load_session(path=WEIGHTS):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    # Memory over speed for the 1 GB hosting limit: measured about 100 MB less RSS than the default
    # graph optimisation (which constant-folds the fp16->fp32 weight casts into extra fp32 copies), ~25% slower.
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def preprocess(img: Image.Image) -> np.ndarray:
    """RGB, squashed to 384x384 (no aspect preservation, as in RF-DETR), ImageNet mean/std, NCHW float32."""
    a = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return ((a - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)


def postprocess(boxes: np.ndarray, logits: np.ndarray, size, conf: float = 0.25) -> list:
    """boxes: [300,4] normalised cx,cy,w,h; logits: [300,5] (first 4 = classes). One detection per query and class
    above ``conf`` (DETR style: no NMS), sorted by score."""
    w, h = size
    p = 1.0 / (1.0 + np.exp(-logits[:, : len(CLASSES)]))
    out = []
    for q, c in zip(*np.nonzero(p >= conf), strict=False):
        cx, cy, bw, bh = boxes[q]
        box = (
            float(np.clip((cx - bw / 2) * w, 0, w)),
            float(np.clip((cy - bh / 2) * h, 0, h)),
            float(np.clip((cx + bw / 2) * w, 0, w)),
            float(np.clip((cy + bh / 2) * h, 0, h)),
        )
        out.append(Detection(CLASSES[c], float(p[q, c]), box))
    return sorted(out, key=lambda d: -d.score)


def detect(img: Image.Image, session, conf: float = 0.25) -> list:
    boxes, logits = session.run(None, {session.get_inputs()[0].name: preprocess(img)})
    return postprocess(boxes[0], logits[0], img.size, conf)


def draw(img: Image.Image, dets) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    lw = max(2, min(out.size) // 200)
    for det in dets:
        col = COLORS[det.label]
        d.rectangle(det.box, outline=col, width=lw)
        d.text((det.box[0] + 3, max(0, det.box[1] - 12)), f"{det.code} {det.score:.2f}", fill=col)
    return out
