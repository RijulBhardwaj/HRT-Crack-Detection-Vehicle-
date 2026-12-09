---
title: Road Crack Inspector
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: 1.68.0
app_file: streamlit_app.py
pinned: false
---

# Road Crack Inspector

**Live app:** [https://tenwvcfxab9tbqk2rdc6ch.streamlit.app/](https://tenwvcfxab9tbqk2rdc6ch.streamlit.app/)

[![CI](https://github.com/RijulBhardwaj/hrt-crack-detection-vehicle-/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/hrt-crack-detection-vehicle-/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/hrt-crack-detection-vehicle-&branch=main&mainModule=streamlit_app.py)

A Streamlit tool for city and county road-maintenance teams: upload road photos or a **dashcam video plus a GPX/CSV track**, get asphalt damage detected and classified (D00 longitudinal, D10 transverse, D20 alligator cracks, D40 potholes), a PCI-style condition index, and a **prioritised municipal work order** (GeoJSON for GIS + CSV). The original concrete-wall crack classifier is kept in separate "Concrete" modes. It is the vision module of the HRT crack-detection vehicle project.

> **Honest scope.** The road detector is a public RDD2022 model (RF-DETR Nano, Apache-2.0) that we re-measured on a 300-image sample, not on your roads or camera. The condition index is an uncalibrated heuristic, **not an ASTM D6433 PCI**. The older concrete classifier does **not** work on asphalt (measured below). A person must confirm every finding on site.

## Use cases

- **Road-maintenance coordinators** with dashcam clips (or phone photos) and a GPS track, who today scroll through footage by hand: the app turns an hour of video into a ranked list of road segments (P1 urgent .. P4 monitor) with coordinates, which opens directly in QGIS/ArcGIS or a spreadsheet.
- **Triage before a survey**: decide where to send the inspector first, at roughly the cost of a CPU instance and no per-km licence. It does not replace a certified PCI survey.
- **Concrete wall inspection**: single photos, geotagged batches with a printable report, or a tiled scan of a large image.

Not tested with any real municipality.

## Screenshots

<img src="docs/screenshots/road-damage.png" width="48%" alt="Road damage page">
<img src="docs/screenshots/road-survey.png" width="48%" alt="Road survey page">
<img src="docs/screenshots/concrete-single.png" width="48%" alt="Concrete single image page">
<img src="docs/screenshots/about.png" width="48%" alt="About the models page">

Screenshots of the running app (Playwright, CPU, bundled samples).

## Features

| Mode | What it does |
|---|---|
| **Road damage (asphalt)** | Photos or a zip; boxes for D00/D10/D20/D40, PCI-style index per photo, P1-P4 priority, segment table, map, work-order downloads |
| **Road survey (video + GPS)** | Samples a frame every 0.5-10 s from a dashcam video, places frames on a GPX/CSV track (timestamps or evenly spread), chains them into ~50 m segments, exports GeoJSON + CSV |
| **Concrete: single image** | Crack probability, verdict at an adjustable threshold, Grad-CAM overlay, crack extent, severity |
| **Concrete: batch inspection** | Many photos or one `.zip`; reads EXIF GPS/time; sortable table with thumbnails; `st.map` of geotagged cracks; CSV and printable HTML report (browser Print > Save as PDF) |
| **Concrete: tiled scan** | Slides a window (113/227/454 px, 0-50% overlap) over a large image and marks the windows that contain cracks |
| **About the models** | Metrics from `results/`, each labelled with what it was measured on |

Bundled samples (`samples/`): two real METU-style crops (cropped from `assets/demo.png`), a **synthetic** 4x3 mosaic stitched from flipped copies of them, and a 6-photo zip with **invented** GPS coordinates, for trying every mode offline.

## Results

### Road damage detector

Measured by `tools/eval_road_damage.py` on a **seeded random sample of 300 images** of the held-out split of the RDD2022 export `dronefreak/RDD2022` (CC BY-SA 4.0; six countries; 199 images with damage; 448 boxes). Output: `results/road_damage_metrics.json`.

| | Before (concrete classifier on these 300 asphalt photos, image-level, p>=0.5) | After (RF-DETR detector, image-level, conf>=0.25) |
|---|---|---|
| Precision | 65.6% | 91.6% |
| Recall | 95.0% | 93.5% |
| Accuracy | 63.7% | 90.0% |
| Clean roads wrongly flagged | 99 of 101 | 17 of 101 |

Detector box-level AP@50 (IoU 0.5, VOC all-point) on the same 300 images: **mAP@50 62.1%**; D00 52.9, D10 46.3, D20 75.5, D40 73.7. The model card reports mAP@50 60.85% on the full split, so the sample agrees. One sample, no confidence intervals (expect +-5 points); the label "damage present" means any of the four classes (the export drops "other" classes). The model's own training split comes from the same export, so the numbers are in-distribution, not a field test. The 8 bundled sample photos were chosen where the detector works (demo, not a metric).

### Concrete classifier

Source: `results/metrics.json`, produced by `python -m src.evaluate` on the **held-out test split of 6,000 images** (3,000 per class) of the Ozgenel concrete dataset. Positive class = crack.

| Metric | Value |
|---|---|
| Accuracy | 99.92% |
| Precision | 99.93% |
| Recall | 99.90% |
| F1 | 99.92% |

Confusion matrix (rows true, columns predicted): no crack 2998 / 2; crack 3 / 2997. Training: 28,000 train and 6,000 validation images, 3 epochs, validation accuracy 99.72 / 99.87 / 99.87% (`results/train_log.json`).

These numbers are optimistic: crops are split randomly, so neighbouring crops of one wall can fall in both train and test, and all images come from one campus. Nothing in this repo was measured on asphalt, other materials, other cameras or infrared images. The About page also shows the model's output on the two bundled samples (n=2, a sanity check, not an accuracy figure).

## How it works

```text
streamlit_app.py  ->  src/ (logic)
  road:      roaddamage -> pci -> survey (track, video) -> workorder
  concrete:  model -> predict -> severity -> tiles / inspection -> report
  shared:    exif, uploads, samples, about, paths
  training:  data, train, evaluate
```

### Road damage

- **Road detector** (`src/roaddamage.py`): `dronefreak/rdd2022-rfdetr-nano` (RF-DETR Nano, 30.5 M params, 384 px, Apache-2.0, pinned revision) exported to ONNX by `tools/export_road_damage.py`, weights stored as fp16 (60 MB, computed in fp32), run with onnxruntime on CPU. DETR-style output: no NMS.
- **Condition index** (`src/pci.py`): 100 minus deduct points per class from the share of the photo covered by that class's boxes (D20 and D40 weigh most; 2nd and later deducts count 60%), bands as in ASTM D6433 (Good 86-100 .. Failed 0-10). Hand-set, uncalibrated; box area overstates thin cracks. Priority P1..P4 comes from the band; any pothole is at least P2.
- **Video + GPS** (`src/video.py`, `src/track.py`, `src/survey.py`): OpenCV frame sampling; GPX/CSV parsing (defusedxml); linear interpolation by timestamp (clip assumed to start at the first track point, shiftable) or evenly along an untimestamped track.
- **Work order** (`src/workorder.py`): geo-referenced frames chained in order into segments of ~N m; GeoJSON (segment lines + finding points) and CSV.

### Concrete classifier

- Model: ImageNet-pretrained MobileNetV3-Small, last layer replaced by 2 classes (`src/model.py`). Input: RGB squashed to 224x224, ImageNet mean/std. 6.2 MB weights, CPU inference.
- Grad-CAM on the last conv block (7x7, upsampled), normalised by its own maximum. It shows relative attention, so it highlights something even on clean surfaces; read it with the probability.
- Severity (`src/severity.py`) is an **uncalibrated triage heuristic, not a measured metric**: `none` below the threshold; otherwise graded by crack extent = share of cells of a 3x3 grid (each scored by the model alone) flagged as crack: low < 25% (1-2 cells), medium 25-49% (3-4), high >= 50% (5+). Cut-points were hand-picked so the bundled crack sample (4 of 9 cells) is *medium*; not validated against any standard, and it says nothing about crack width or depth.
- Tiled scan: each window is scored independently, which matches how the model was trained (crops of larger photos). A whole large photo squashed to 224 px loses fine cracks, so use the tiled mode for high-resolution images.

Module layout: `streamlit_app.py` (UI) with logic in `src/` (`roaddamage`, `pci`, `track`, `video`, `survey`, `workorder`, `model`, `predict`, `severity`, `exif`, `tiles`, `inspection`, `report`, `about`, `samples`, `paths`, `uploads`; `data`, `train` and `evaluate` for training).

## Limitations

- The concrete classifier is for concrete walls only. The road detector was measured on RDD2022 images (dashcam/phone/drone from six countries); other cameras, night, rain and lane-marking-heavy scenes are untested, and it misses/over-boxes thin cracks (D00/D10 AP@50 about 46-53%).
- Videos: frames capped at 200, `mp4v/H.264` support depends on the OpenCV build; GPS alignment is only as good as the clip/track clock offset. The bundled demo clip is 8 photos concatenated (not real driving) with an invented track.
- Severity and map are heuristics/aids; EXIF GPS is only as accurate as the phone that wrote it, and many apps strip it.
- Binary classification only: no crack type, width, length or location beyond the Grad-CAM region.
- The dataset is not redistributed here. A grouped split by source photo is not possible with the public file names.

## Quick start

```bash
git clone https://github.com/RijulBhardwaj/hrt-crack-detection-vehicle- && cd hrt-crack-detection-vehicle-
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check . && python -m pytest -q
```

The suite has 30 tests (unit tests plus `AppTest` smoke tests) in `tests/test_app.py`, `tests/test_model.py` and `tests/test_road.py`. CI (`.github/workflows/ci.yml`) runs on Python 3.13.

## Deploy

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/hrt-crack-detection-vehicle-&branch=main&mainModule=streamlit_app.py)

**Streamlit Community Cloud**: share.streamlit.io > New app > this repo, branch `main`, main file `streamlit_app.py`, Python 3.13, no secrets needed. `requirements.txt` is pinned and installs CPU torch plus onnxruntime/OpenCV. The repo carries a 60 MB ONNX file (weights/); a 200 MB upload limit is set in `.streamlit/config.toml`. Measured here (Linux, 4 cores) as peak RSS of the Streamlit process: about 330 MB after the two road pages (torch is imported lazily), and a worst-case peak of about 540 MB after touring every page (the app frees the other model family on each page, caps caches at one entry and limits glibc malloc arenas; it was about 920 MB before these changes). Road detection takes about 0.6-0.8 s per image on 4 cores. Not yet deployed or tested on share.streamlit.io.

The YAML header at the top of this file is kept for Hugging Face Spaces (Streamlit SDK; Spaces may require a paid plan).

Re-measure the road detector (downloads ~80 MB from huggingface.co): `python -m tools.eval_road_damage --n 300 --seed 0`. Re-export the ONNX: `python tools/export_road_damage.py` (needs `rfdetr`).

Retrain/evaluate the concrete model (needs the 230 MB dataset): `python -m src.data && python -m src.train --epochs 3 && python -m src.evaluate`.

## Project structure

```text
streamlit_app.py     Streamlit UI (road, concrete and About pages)
src/                 Detector, condition index, GPS/video survey, work order, concrete classifier, training
tools/               eval_road_damage.py, export_road_damage.py, make_road_samples.py
weights/             crack_mobilenetv3s.pt, rdd2022_rfdetr_nano_fp16.onnx
results/             metrics.json, road_damage_metrics.json, train_log.json, plots
samples/             Bundled demo photos, zip, video and track
tests/               pytest suite
docs/                DECISIONS.md and screenshots/
assets/              README art and demo image
HRT Crack Detection/ Empty placeholder files for the infrared steel-crack idea
```

## Roadmap

The long-term HRT idea is a vehicle that finds hidden cracks in steel with infrared thermal imaging (heating rod + IR camera + detector after Yang et al., IEEE Access 7, 2019). The files in [`HRT Crack Detection/`](HRT%20Crack%20Detection/) are empty placeholders (plus a short `requirements.txt`); the paper's reported 95.54% accuracy is the paper's claim, not a result of this repo. Next: a road-surface dataset and grouped, cross-site evaluation.

## Credits

**Road detector.** `dronefreak/rdd2022-rfdetr-nano` (Apache-2.0, DetectionBench) fine-tuned from RF-DETR Nano (Roboflow, Apache-2.0). Training/eval data: RDD2022, Arya et al., [arXiv:2209.08538](https://arxiv.org/abs/2209.08538), redistributed as `dronefreak/RDD2022` under CC BY-SA 4.0. The bundled `samples/road_*.jpg` and `road_demo.mp4` are RDD2022 test-split photos (Japan) under CC BY-SA 4.0: share-alike applies to them.

**Concrete classifier.** Concrete Crack Images for Classification, Cagri Firat Ozgenel, Mendeley Data V2, 2019, [doi:10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled sample crops come from this dataset (resized). Please also cite Ozgenel and Sorguc, ISARC 2018, and Zhang et al., ICIP 2016.

## Licence

No licence file chosen yet. The dataset is CC BY 4.0.

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
