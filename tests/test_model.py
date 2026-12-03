import os

import pytest
from PIL import Image

from src.model import CLASSES, build, load
from src.predict import gradcam, predict

W = "weights/crack_mobilenetv3s.pt"


def test_untrained_model_predicts_valid_distribution():
    p = predict(Image.new("RGB", (227, 227), "gray"), build().eval())
    assert set(p) == set(CLASSES) and abs(sum(p.values()) - 1) < 1e-4


@pytest.mark.skipif(not os.path.exists(W), reason="weights not trained yet")
def test_trained_weights_load_and_predict_with_heatmap():
    m, img = load(W), Image.new("RGB", (227, 227), "gray")
    assert max(predict(img, m), key=predict(img, m).get) in CLASSES
    assert gradcam(img, m).size == img.size
