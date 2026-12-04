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

A Streamlit tool for city road-maintenance teams and campus or hostel facilities managers: drop in photos, get a crack probability, a Grad-CAM heatmap showing *where*, a severity triage, a map of geotagged findings, and a printable report. It is the vision module of the HRT crack-detection vehicle project.

> **Honest scope.** The classifier was trained on 227 px crops of **concrete** walls (METU campus, 458 source photos). It has **not been validated on asphalt or any road surface**. Use it as a screening aid that points a human at photos worth a closer look, not as a condition rating.

## Demo

<img src="assets/screenshot_single.png" width="48%"> <img src="assets/screenshot_batch.png" width="48%">
<img src="assets/screenshot_tiles.png" width="48%"> <img src="assets/screenshot_about.png" width="48%">

Screenshots of the running app (Playwright, CPU). No hosted instance exists yet.

| Mode | What it does |
|---|---|
| **Single image** | Crack probability, verdict at an adjustable threshold, Grad-CAM overlay, crack extent, severity |
| **Batch inspection** | Many photos or one `.zip`; reads EXIF GPS/time; sortable table with thumbnails; `st.map` of geotagged cracks; CSV and printable HTML report (browser Print > Save as PDF) |
| **Tiled scan** | Slides a window (113/227/454 px, 0-50% overlap) over a large image and marks the windows that contain cracks |
| **About the model** | Metrics from `results/`, each labelled with what it was measured on |

Bundled samples (`samples/`): two real METU-style crops (cropped from `assets/demo.png`), a **synthetic** 4x3 mosaic stitched from flipped copies of them, and a 6-photo zip with **invented** GPS coordinates, for trying every mode offline.

## How it works

- Model: ImageNet-pretrained MobileNetV3-Small, last layer replaced by 2 classes (`src/model.py`). Input: RGB squashed to 224x224, ImageNet mean/std. 6.2 MB weights, CPU inference.
- Grad-CAM on the last conv block (7x7, upsampled), normalised by its own maximum. It shows relative attention, so it highlights something even on clean surfaces; read it with the probability.
- Severity (`src/severity.py`) is an **uncalibrated triage heuristic, not a measured metric**: `none` below the threshold; otherwise graded by crack extent = share of cells of a 3x3 grid (each scored by the model alone) flagged as crack: low < 25% (1-2 cells), medium 25-49% (3-4), high >= 50% (5+). Cut-points were hand-picked so the bundled crack sample (4 of 9 cells) is *medium*; not validated against any standard, and it says nothing about crack width or depth.
- Tiled scan: each window is scored independently, which matches how the model was trained (crops of larger photos). A whole large photo squashed to 224 px loses fine cracks, so use the tiled mode for high-resolution images.

Layout: `streamlit_app.py` (UI) with logic in `src/` (`model`, `predict`, `severity`, `exif`, `tiles`, `inspection`, `report`, `about`, `samples`; `data`/`train`/`evaluate` for training).

## Metrics

Source: `results/metrics.json`, produced by `python -m src.evaluate` on the **held-out test split of 6,000 images** (3,000 per class) of the same dataset. Positive class = crack.

| Metric | Value |
|---|---|
| Accuracy | 99.92% |
| Precision | 99.93% |
| Recall | 99.90% |
| F1 | 99.92% |

Confusion matrix (rows true, columns predicted): no crack 2998 / 2; crack 3 / 2997. Training: 28,000 train and 6,000 validation images, 3 epochs, validation accuracy 99.72 / 99.87 / 99.87% (`results/train_log.json`).

These numbers are optimistic: crops are split randomly, so neighbouring crops of one wall can fall in both train and test, and all images come from one campus. Nothing in this repo was measured on asphalt, other materials, other cameras or infrared images. The About page also shows the model's output on the two bundled samples (n=2, a sanity check, not an accuracy figure).

## Limitations

- Domain shift: concrete walls, not asphalt. Road shadows, tar seams, paint lines, potholes, wet surfaces and vehicles are untested and may cause false alarms or misses.
- Severity and map are heuristics/aids; EXIF GPS is only as accurate as the phone that wrote it, and many apps strip it.
- Binary classification only: no crack type, width, length or location beyond the Grad-CAM region.
- The dataset is not redistributed here. A grouped split by source photo is not possible with the public file names.

## Run and deploy

```bash
pip install -r requirements.txt          # CPU-only torch via the PyTorch CPU index; Python 3.13 tested
streamlit run streamlit_app.py
pip install -r requirements-dev.txt && python -m pytest -q    # 17 tests incl. AppTest smoke tests
```

**Streamlit Community Cloud**: share.streamlit.io > New app > this repo, branch `main`, main file `streamlit_app.py`. `requirements.txt` is pinned and installs CPU torch. The app peaked at about 330 MB RSS in an earlier measurement of one prediction plus Grad-CAM (Windows), well under the platform limits. Not yet deployed or tested there.

The YAML header at the top of this file is kept for Hugging Face Spaces (Streamlit SDK; Spaces may require a paid plan).

Retrain/evaluate (needs the 230 MB dataset): `python -m src.data && python -m src.train --epochs 3 && python -m src.evaluate`.

## Roadmap

The long-term HRT idea is a vehicle that finds hidden cracks in steel with infrared thermal imaging (heating rod + IR camera + detector after Yang et al., IEEE Access 7, 2019). The files in [`HRT Crack Detection/`](HRT%20Crack%20Detection/) are empty placeholders; the paper's reported 95.54% accuracy is the paper's claim, not a result of this repo. Next: a road-surface dataset and grouped, cross-site evaluation.

## Dataset credit

Concrete Crack Images for Classification, Cagri Firat Ozgenel, Mendeley Data V2, 2019, [doi:10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled sample crops come from this dataset (resized). Please also cite Ozgenel and Sorguc, ISARC 2018, and Zhang et al., ICIP 2016.

## Licence

No licence file chosen yet. The dataset is CC BY 4.0.
