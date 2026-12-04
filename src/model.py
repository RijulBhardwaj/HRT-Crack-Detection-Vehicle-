"""MobileNetV3-Small binary classifier (0 = no crack, 1 = crack).

Input contract (identical to training, see src/train.py): RGB, squashed to 224x224
(no aspect preservation), ImageNet mean/std normalisation.
"""
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

CLASSES = ["no crack", "crack"]
SIZE = 224
_MEAN, _STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
eval_tf = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "crack_mobilenetv3s.pt"


def build(pretrained: bool = False) -> nn.Module:
    w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v3_small(weights=w)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


def load(path=WEIGHTS) -> nn.Module:
    """Load weights; the default path is resolved from the repo root, not the cwd."""
    m = build()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()
