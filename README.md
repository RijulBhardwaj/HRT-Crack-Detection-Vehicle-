# HRT-Crack-Detection-Vehicle

Below is the same professional README but **formatted exactly as a README.md file**, using proper Markdown syntax, bold text, headings, code blocks, and lists.
You can copy and paste this directly into **README.md**.

---

# **Infrared Thermal Imaging-Based Crack Detection Using Improved Faster R-CNN**

This repository provides a complete implementation of an infrared thermal imaging crack detection system based on the improved Faster R-CNN architecture described in the IEEE Access publication *Infrared Thermal Imaging-Based Crack Detection Using Deep Learning (2019)*. The system detects and classifies penetrating cracks, non-penetrating cracks, and shallow surface scratches in steel plates using thermal imaging and deep learning.

---

## **1. Overview**

Traditional optical inspection methods struggle to detect cracks hidden under rust, oxide layers, or surface contaminants. Infrared thermal imaging overcomes these issues by revealing temperature gradients across defects. When combined with a deep learning model optimized for small, elongated cracks, accurate and automated crack detection becomes possible.

This repository implements the improved Faster R-CNN system described in the referenced IEEE paper, integrating:

* **VGG-16 backbone with transfer learning**
* **Multi-level feature fusion via FPN**
* **25 anchor configurations optimized for cracks**
* **Custom training and inference pipelines**
* **COCO-format dataset support and conversion utilities**

---

## **2. System Workflow**

1. A rolling electric heating rod thermally excites the steel surface from one direction.
2. An infrared camera captures thermal images representing surface temperature distribution.
3. Cracks interrupt heat conduction and produce temperature gradients.
4. Images are preprocessed and labeled.
5. An improved Faster R-CNN model detects cracks and classifies crack types.

---

## **3. Key Features**

* **Multi-level feature fusion** (stage 1, stage 3, stage 5 of VGG-16)
* **FPN-based architecture** to preserve small-object features
* **Custom anchor generator** (5 scales × 5 aspect ratios)
* **Transfer learning** using ImageNet-pretrained weights
* **Dataset utilities** including LabelImg XML → COCO JSON converter
* **End-to-end training and inference scripts**
* **Production-grade project structure**

---

## **4. Project Structure**

```text
HRT-Crack-Detection/
├─ src/
│  └─ hrt_crack_detection/
│     ├─ __init__.py
│     ├─ model.py
│     ├─ datasets.py
│     ├─ train.py
│     └─ infer.py
├─ tools/
│  └─ labelimg_to_coco.py
├─ data/
│  ├─ images/
│  └─ annotations/
├─ checkpoints/
├─ requirements.txt
├─ setup.py
└─ README.md
```

---

## **5. Installation**

Install dependencies:

```bash
pip install -r requirements.txt
```

Install package in editable mode:

```bash
pip install -e .
```

CUDA support is recommended for training.

---

## **6. Dataset Preparation**

### **6.1 Image Format**

* Images must be infrared thermal images.
* Grayscale images are automatically converted to RGB for compatibility with VGG-16.

### **6.2 Annotation Classes**

COCO-format categories:

| **ID** | **Label**             |
| ------ | --------------------- |
| 1      | Penetrating crack     |
| 2      | Non-penetrating crack |
| 3      | Scratch               |

### **6.3 Convert LabelImg XML to COCO JSON**

```bash
python tools/labelimg_to_coco.py \
  --xml_dir data/xml_labels \
  --images_dir data/images \
  --output data/annotations/train.json
```

---

## **7. Training**

Run the training pipeline:

```bash
python -m hrt_crack_detection.train \
  --images_dir data/images \
  --annotations data/annotations/train.json \
  --epochs 50 \
  --batch_size 1
```

Training details:

* **Batch size:** 1
* **Learning rate:** 0.0001
* **Weight decay:** 0.0005
* **Optimizer:** SGD with momentum 0.9

Checkpoints are saved automatically in the `checkpoints/` directory.

---

## **8. Inference**

Run inference on a single image:

```bash
python -m hrt_crack_detection.infer \
  --checkpoint checkpoints/model_epoch_050.pth \
  --image data/images/test_image.png \
  --output prediction.png
```

The output image contains bounding boxes and crack type predictions.

---

## **9. Model Architecture Summary**

### **9.1 Backbone**

* VGG-16 convolutional layers used as feature extractor
* Stage-1, stage-3, and stage-5 features fused using a Feature Pyramid Network

### **9.2 Region Proposal Network Improvements**

* 25 anchors per location
* Anchor scales: 2, 4, 6, 8, 10
* Aspect ratios: 0.25, 0.5, 1, 2, 4
* Enhanced detection of elongated and thin cracks

### **9.3 Detection Head**

* Standard Faster R-CNN classification and bounding box regression branches
* Improved detection of small-scale defect patterns

---

## **10. Experimental Performance**

As reported in the original study:

* **Detection accuracy:** 95.54 percent
* **Mean Average Precision (mAP):** 92.41 percent
* **Significant improvement over:**

  * Sobel
  * Canny
  * HOG-SVM
  * YOLOv3
  * Baseline Faster R-CNN

Actual performance may vary depending on:

* Image noise
* Surface emissivity variations
* Annotation quality
* Heating uniformity

---

## **11. Citation**

If using this work in research, cite the original publication:

```
Jun Yang, Wei Wang, Guang Lin, Qing Li, Yeqing Sun, and Yixuan Sun,
"Infrared Thermal Imaging-Based Crack Detection Using Deep Learning,"
IEEE Access, vol. 7, pp. 182060–182077, 2019.
doi: 10.1109/ACCESS.2019.2958264
```

---

## **12. License**

This repository is intended for academic and research purposes. Users are responsible for ensuring compliance with IEEE content and licensing regulations.

---


