---
title: HRT Crack Detection
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

<div align="center">

<img src="assets/logo.svg" alt="HRT Crack Detection logo" width="120">

# HRT Crack Detection Vehicle

**Upload a surface photo, get crack / no-crack with a Grad-CAM heatmap. The vision module of an inspection-vehicle project.**

![Python](https://img.shields.io/badge/python-3.10%2B-0E7490)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-0E7490)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-99.92%25-0E7490)
![Dataset](https://img.shields.io/badge/data-CC%20BY%204.0-0E7490)

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

</div>

## Status

| Part | State |
|---|---|
| Crack / no-crack image classifier (MobileNetV3-Small), training, evaluation, Grad-CAM, Gradio demo | **Built and measured** (results below) |
| Infrared thermal Faster R-CNN detector (`HRT Crack Detection/`) | **Skeleton only**: the files exist but are empty placeholders. Roadmap. |
| Vehicle, heating rod, infrared camera, on-board inference | **Roadmap**, no hardware work in this repo yet |

## Features

- Transfer learning from an ImageNet-pretrained MobileNetV3-Small (6 MB weights, committed), trained on CPU in about 18 minutes.
- Stratified 70/15/15 train/val/test split with a fixed seed; the test split is only used by `src.evaluate`.
- Grad-CAM heatmap showing where the model looks.
- Gradio app, ready for Hugging Face Spaces (YAML header above).
- Dataset download script with SHA-256 check. The dataset is not committed.

## Architecture

```mermaid
flowchart LR
    A[Mendeley dataset\n40,000 images] -->|src.data| B[Stratified split\n28k / 6k / 6k]
    B -->|src.train| C[MobileNetV3-Small\nfine-tuned on CPU]
    C --> D[weights/*.pt]
    D -->|src.evaluate| E[results/\nmetrics + confusion matrix]
    D -->|src.predict| F[label + Grad-CAM]
    D -->|app.py| G[Gradio demo]
```

## Quickstart

Commands below are the ones used to produce the results (Windows, Python 3.12, CPU).

```bash
python -m venv venv && source venv/Scripts/activate      # Linux/macOS: venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m src.data                 # download (230 MB), verify SHA-256, extract, split
python -m src.train --epochs 3     # about 18 min on a 20-thread CPU
python -m src.evaluate             # writes results/metrics.json + confusion_matrix.png
python -m src.predict some.jpg --cam heat.png
python -m pytest -q
python app.py                      # http://127.0.0.1:7860
```

Extraction of the `.rar` uses `tar` (bsdtar), then `7z` or `unrar` as fallbacks.

## Results

Held-out test split: **6,000 images** (3,000 per class), never used for training or model selection. Training used all 28,000 training images for 3 epochs (1,105 s on CPU); the checkpoint was chosen on the 6,000-image validation split.

| Metric (positive class = crack) | Value |
|---|---|
| Accuracy | 99.92% |
| Precision | 99.93% |
| Recall | 99.90% |
| F1 | 99.92% |

Confusion matrix (rows = true, columns = predicted):

| | pred no crack | pred crack |
|---|---|---|
| **true no crack** | 2998 | 2 |
| **true crack** | 3 | 2997 |

Raw numbers: [`results/metrics.json`](results/metrics.json), [`results/train_log.json`](results/train_log.json), [`results/confusion_matrix.png`](results/confusion_matrix.png). Example heatmap: [`results/gradcam_example.png`](results/gradcam_example.png).

**Read these numbers with care.** The 40,000 images are 227x227 crops cut from only 458 high-resolution photos of METU campus buildings, and the split is random per image, so neighbouring crops of the same wall can land in both train and test. The score is therefore optimistic for new buildings, cameras and materials. A split grouped by source photo is not possible with the public file names. This is concrete only; it has not been validated on steel, asphalt or infrared images.

## Dataset credit

Concrete Crack Images for Classification, Çağlar Fırat Özgenel, Mendeley Data, V2, 2019, [doi:10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Not redistributed here; `src/data.py` downloads it from Mendeley Data. Changes made: resized to 224x224 and split into train/val/test.

Please also cite: Özgenel, Ç.F., Gönenç Sorguç, A., "Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings", ISARC 2018, Berlin; and Zhang et al., "Road Crack Detection Using Deep Convolutional Neural Network", ICIP 2016.

## Roadmap

The long-term idea (HRT) is a vehicle that finds hidden cracks in steel plates with infrared thermal imaging:

1. A rolling electric heating rod excites the steel surface from one direction.
2. An infrared camera records the temperature distribution; cracks interrupt heat conduction and show as gradients.
3. A detector classifies penetrating cracks, non-penetrating cracks and shallow scratches.

Planned work, in order:

- [ ] Infrared Faster R-CNN detector following Yang et al., *IEEE Access* 7, 182060-182077, 2019 (doi:10.1109/ACCESS.2019.2958264): VGG-16 backbone with FPN, 25 anchors (scales 2, 4, 6, 8, 10 x ratios 0.25, 0.5, 1, 2, 4), LabelImg-to-COCO tooling. The paper reports 95.54% detection accuracy and 92.41% mAP; **that is the paper's claim, not a result of this repo**. The empty placeholder files live in [`HRT Crack Detection/`](HRT%20Crack%20Detection/).
- [ ] Collect or obtain a thermal dataset (none is included).
- [ ] Grouped, cross-site evaluation of the classifier.
- [ ] Hardware: heating rod, thermal camera, vehicle platform, on-board inference.

## Hugging Face Spaces

Create a Gradio Space, push this repo (`weights/crack_mobilenetv3s.pt` is committed), done. See the note on plan requirements in the pull request.

## Licence

No licence file has been chosen yet. The dataset is CC BY 4.0 (above).
