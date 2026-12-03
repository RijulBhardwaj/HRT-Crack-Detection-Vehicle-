"""MobileNetV3-Small binary classifier (0 = no crack, 1 = crack)."""
import torch
from torch import nn
from torchvision import models, transforms

CLASSES = ["no crack", "crack"]
SIZE = 224
_MEAN, _STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
eval_tf = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])


def build(pretrained: bool = False) -> nn.Module:
    w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v3_small(weights=w)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


def load(path: str = "weights/crack_mobilenetv3s.pt") -> nn.Module:
    m = build()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()
