import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import about, report, samples
from src.exif import make_exif, read_exif
from src.inspection import expand_uploads, inspect_all, to_csv
from src.model import CLASSES, SIZE, eval_tf, load
from src.predict import cam_to_size, crack_probability, gradcam, gradcam_map, predict, predict_batch
from src.severity import coverage, grid_extent, severity
from src.tiles import draw_grid, scan, tile_boxes


@pytest.fixture(scope="module")
def model():
    return load()


def jpeg(img, **kw):
    b = io.BytesIO(); img.save(b, "JPEG", **kw); return b.getvalue()


def test_preprocessing_shape_and_normalisation():
    x = eval_tf(Image.new("RGB", (640, 300), (124, 116, 104)))
    assert tuple(x.shape) == (3, SIZE, SIZE) and abs(float(x.mean())) < 0.1


def test_predict_distribution_and_range(model):
    p = predict(samples.open_sample("Concrete crack (METU sample)"), model)
    assert set(p) == set(CLASSES) and abs(sum(p.values()) - 1) < 1e-5 and all(0 <= v <= 1 for v in p.values())
    assert p["crack"] > 0.9
    assert predict(samples.open_sample("Clean concrete (METU sample)"), model)["no crack"] > 0.9


def test_predict_batch_matches_single(model):
    ims = [samples.open_sample(n) for n in samples.SINGLES]
    b = predict_batch(ims, model)
    assert b.shape == (2,) and np.allclose(b, [crack_probability(i, model) for i in ims], atol=1e-4)
    assert predict_batch([], model).shape == (0,)


def test_gradcam_shapes(model):
    img = Image.new("RGB", (300, 200), "gray")
    cam = gradcam_map(img, model)
    assert cam.shape == (7, 7) and 0 <= cam.min() and cam.max() <= 1
    assert cam_to_size(cam, (300, 200)).shape == (200, 300)
    assert gradcam(img, model).size == (300, 200)


def test_gradcam_focuses_on_crack(model):
    img = samples.open_sample("Concrete crack (METU sample)")
    assert coverage(gradcam_map(img, model)) > 0


def test_severity_logic():
    assert severity(0.3, 0.9, 0.5) == "none"
    assert severity(0.9, 1 / 9) == "low" and severity(0.9, 2 / 9) == "low"
    assert severity(0.9, 3 / 9) == "medium" and severity(0.9, 4 / 9) == "medium"
    assert severity(0.9, 5 / 9) == "high" and severity(0.9, 1.0) == "high"
    assert severity(0.9, 0.9, threshold=0.95) == "none"
    assert coverage(np.array([[1.0, 0.2], [0.6, 0.0]])) == 0.5


def test_bundled_samples_get_sensible_tiers(model):
    crack, clean = (samples.open_sample(n) for n in samples.SINGLES)
    assert grid_extent(crack, model) == pytest.approx(4 / 9)
    assert severity(crack_probability(crack, model), grid_extent(crack, model)) == "medium"
    assert severity(crack_probability(clean, model), grid_extent(clean, model)) == "none"


def test_exif_roundtrip_and_missing():
    img = Image.new("RGB", (32, 32))
    data = jpeg(img, exif=make_exif(18.5204, -73.8567, "2026:11:05 09:30:00"))
    e = read_exif(Image.open(io.BytesIO(data)))
    assert e["lat"] == pytest.approx(18.5204, abs=1e-3) and e["lon"] == pytest.approx(-73.8567, abs=1e-3)
    assert e["time"] == "2026-11-05 09:30:00"
    assert read_exif(Image.open(io.BytesIO(jpeg(img)))) == {"lat": None, "lon": None, "time": None}
    south = read_exif(Image.open(io.BytesIO(jpeg(img, exif=make_exif(-33.9, 151.2)))))
    assert south["lat"] < 0 < south["lon"]


def test_tile_boxes_cover_image():
    boxes = tile_boxes(500, 300, 227, 227)
    assert max(b[2] for b in boxes) == 500 and max(b[3] for b in boxes) == 300
    assert all(b[2] - b[0] == 227 and b[3] - b[1] == 227 for b in boxes)
    assert tile_boxes(100, 100, 227, 227) == [(0, 0, 100, 100)]


def test_tile_scan_finds_cracks(model):
    img = Image.open(samples.DIR / "mosaic_synthetic.jpg")
    boxes, probs = scan(img, model)
    assert len(boxes) == 12 and int((probs >= 0.5).sum()) == 4
    assert draw_grid(img, boxes, probs).size == img.size


def test_zip_batch_csv_report(model):
    files = expand_uploads([("a.zip", samples.geotagged_zip()), ("notes.txt", b"x")])
    assert len(files) == 6
    df = inspect_all(files, model)
    assert len(df) == 6 and df["lat"].notna().all() and df["crack_probability"].between(0, 1).all()
    assert set(df["severity"]) <= {"none", "low", "medium", "high"} and (df["severity"] != "none").sum() == 4
    csv = pd.read_csv(io.BytesIO(to_csv(df)))
    assert "thumb" not in csv and len(csv) == 6
    html = report.build_html(df)
    assert html.startswith("<!doctype html>") and "IMG_001.jpg" in html and "heuristic" in html


def test_bad_image_does_not_break_batch(model):
    df = inspect_all([("bad.jpg", b"not an image")], model)
    assert df.loc[0, "severity"].startswith("error")


def test_real_metrics_consistent():
    m = about.load_metrics()
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == m["n"] == 6000
    assert m["accuracy"] == pytest.approx((m["tn"] + m["tp"]) / m["n"])
