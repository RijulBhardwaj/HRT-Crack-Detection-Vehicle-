# Upgrade decisions (v2): elephant / goldfish review

Elephant = what we know about this repo (data, constraints, past bugs, Streamlit Community Cloud limits: ~1 GB RAM, CPU only,
cold starts). Goldfish = would a first-time user understand and value it in 10 seconds?

Research basis (Hugging Face model/dataset cards read in this session; the commercial-product remarks are from general knowledge, no product was fetched or tested): RDD2022 (Arya et al., arXiv:2209.08538) is the standard multi-country
asphalt damage benchmark (D00 longitudinal, D10 transverse, D20 alligator, D40 pothole); Hugging Face hosts several RDD2022 detectors
(YOLOv8/YOLO26 under AGPL-3.0, an MIT YOLOv12 that needs an unreleased fork, RF-DETR under Apache-2.0). Commercial/product category:
dashcam road-survey services (RoadBotics-style, Vialytics-style) sell *segment condition scores + a map + a work order*, not boxes;
municipal pain points are cost per km surveyed, getting from images to a prioritised list, and GIS export. No product was tested here.
Persona: a small-city or county road-maintenance coordinator who has dashcam clips and a GPX/CSV track and needs a ranked repair list.

| Item | Elephant | Goldfish | Verdict |
|---|---|---|---|
| Concrete MobileNetV3 classifier (crack / no crack) | 99.9% on its own test split, but one campus; measured here on 300 asphalt photos: precision 65.6%, flags 98% of clean roads | "Crack probability" is easy to grasp, but wrong for roads | KEEP (relabelled "Concrete: ..."), warn prominently |
| Grad-CAM, 3x3 extent severity | Heuristic, only meaningful for the concrete model | Nice picture, no actionable output | KEEP (concrete pages only) |
| Batch EXIF report / CSV / HTML | Works; EXIF GPS often stripped | Useful for phone photos | KEEP |
| Tiled scan | Good for big concrete photos | Niche | KEEP |
| RDD2022 road-damage detector (RF-DETR Nano, Apache-2.0) | 30.5 M params; fp16-weight ONNX is 60 MB, measured ~0.6-0.8 s/image on 4 CPU cores, ~100-200 MB extra RAM; road path does not import torch | Boxes on cracks and potholes: the first thing a road person expects | ADD |
| AGPL YOLO weights (Quito, dronefreak YOLOv8/26) | AGPL-3.0 would force the whole repo to AGPL; repo has no licence yet | n/a | CUT |
| Video/dashcam frame sampling + GPX/CSV track | opencv-python-headless is ~50 MB; videos up to 200 MB upload limit; frames capped at 200 | "Upload my drive, get a map" is the 10-second pitch | ADD |
| Municipal work-order export (GeoJSON + CSV) | GIS tools (QGIS, ArcGIS) read GeoJSON; segment chaining by distance is simple and testable | Priority list is the deliverable | ADD |
| PCI-style condition index | Real PCI (ASTM D6433) needs sample units and severity levels we cannot measure; so: transparent deduct heuristic, labelled uncalibrated | One number per photo/segment that sorts a list | ADD (honestly labelled) |
| Hosted GPU / larger models (RF-DETR Medium, YOLO) | Does not fit free tier; Nano already close (mAP50 60.9 vs 65.1 on the card) | n/a | CUT |
| Pin `pillow==13.0.0.post1` | Not on PyPI: a clean install fails (found in the clean-venv check) | n/a | FIX (13.0.0) |
