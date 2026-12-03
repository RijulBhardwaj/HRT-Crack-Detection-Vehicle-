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

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon rover robot with a magnifying glass inspecting a cracked brick wall."></td>
<td>
<h1>HRT Crack Detection Vehicle</h1>
<b>Upload a surface photo, get crack or no-crack plus a Grad-CAM heatmap.</b><br>
<b>The vision module of an inspection-vehicle project.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<a href="#results"><img src="https://img.shields.io/badge/TEST_ACCURACY-99.92%25-0E7490?style=for-the-badge&labelColor=0D1117" alt="TEST ACCURACY: 99.92%"></a>
<img src="https://img.shields.io/badge/PYTHON-3.10%2B-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.10+">
<a href="#dataset-credit"><img src="https://img.shields.io/badge/DATASET-CC_BY_4.0-F59E0B?style=for-the-badge&labelColor=0D1117" alt="DATASET: CC BY 4.0"></a>
<img src="https://img.shields.io/badge/STACK-PYTORCH_%2B_GRADIO-EE4C2C?style=for-the-badge&labelColor=0D1117" alt="STACK: PYTORCH + GRADIO">
</p>
<p align="center">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/MobileNetV3-0E7490?style=flat" alt="MobileNetV3">
<img src="https://img.shields.io/badge/Grad--CAM-6D28D9?style=flat" alt="Grad-CAM">
<img src="https://img.shields.io/badge/Gradio-F97316?style=flat&logo=gradio&logoColor=white" alt="Gradio">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/pytest-0A9EDC?style=flat&logo=pytest&logoColor=white" alt="pytest">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=python+-m+src.evaluate;python+app.py" alt="Animated terminal line typing: python -m src.evaluate ; python app.py">

<img src="assets/story.svg" width="100%" alt="Comic strip: a rover robot worries about hidden cracks, builds a MobileNetV3 classifier with Grad-CAM, and reaches 99.92% accuracy on 6,000 held-out test images.">

[Features](#features) · [Architecture](#architecture) · [Results](#results) · [Quickstart](#quickstart) · [Roadmap](#roadmap)

<img src="assets/banner.svg" width="100%" alt="HRT Crack Detection Vehicle: crack / no-crack classifier with Grad-CAM, 99.92% test accuracy on 6,000 held-out images (single-source dataset)">

</div>

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: Crack classification pipeline, Gradio demo and measured results merged (PR #1).
- **2025-12-03**: Repository created; first files uploaded.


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
- Gradio app (and a thin Streamlit wrapper for free hosting, see [Hosting](#hosting)).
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

## Results

<img src="assets/demo.png" width="100%" alt="Gradio demo: a test-split crack image predicted as crack with a Grad-CAM heatmap on the crack, and a test-split non-crack image predicted as no crack">

*The Gradio app run locally on one crack and one non-crack image from the held-out test split.*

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

## Hosting

Not deployed anywhere yet. Options checked against the providers' own docs (2026-12-03):

- **Hugging Face Spaces**: Gradio and Docker Spaces now require a paid plan to create ([Spaces overview](https://huggingface.co/docs/hub/spaces-overview)); only Static Spaces and up to 2 ZeroGPU Gradio Spaces are free. The YAML header at the top of this README is kept for anyone with a paid plan.
- **Streamlit Community Cloud**: free, public or private GitHub repos ([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud)). The [documented limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) are about 2.7 GB memory and 2 CPU cores, and apps sleep after 12 hours without traffic. This app peaked at about 330 MB RSS (Windows, torch CPU, one prediction plus Grad-CAM, measured without Gradio), so it fits. Use `streamlit_app.py` as the main file. Not yet deployed or tested there.
- **Render free web service**: 512 MB RAM, 0.1 CPU, spins down after 15 minutes idle ([docs](https://render.com/docs/free)). Torch plus the web framework is close to that RAM limit, so it is not recommended.

Run the Streamlit version locally with `streamlit run streamlit_app.py`.

## Licence

No licence file has been chosen yet. The dataset is CC BY 4.0 (above).
