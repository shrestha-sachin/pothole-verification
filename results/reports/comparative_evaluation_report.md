# Comparative Evaluation of Pothole Detectors and Vision Transformer-Based Verification in Road Images

**Author:** Sachin Shrestha (University of Wisconsin–Green Bay)  
**Scope:** Controlled course-project model evaluation extending the `pothole-verification` capstone repository (Part 2 Progress Verification + Part 3 Final Technical Report).

---

## 1. Executive Summary & Research Questions

This study evaluates two distinct object detection paradigms—a lightweight one-stage detector (**YOLO11n**) and a two-stage region-based detector (**Faster R-CNN with ResNet-50-FPN**)—alongside a **ViT-Small/16 (`vit_small_patch16_224.dino`)** secondary verifier on identical held-out road imagery.

1. **(RQ1) YOLO11n vs. Faster R-CNN (ResNet-50-FPN):** Evaluated identically in original-image space over `113` held-out test images (`150` ground-truth potholes) from the canonical `curated_v1_exp_f_balanced_50_50` split (`roi` @ `960`), **Faster R-CNN** achieved slightly higher overall detection accuracy (`mAP@0.5 = 0.1115`, `mAP@0.5:0.95 = 0.0385`, `F1 = 0.2230`, `Recall = 0.2267`) than **YOLO11n** (`mAP@0.5 = 0.1074`, `mAP@0.5:0.95 = 0.0354`, `F1 = 0.2029`, `Recall = 0.1867`). Source-stratified analysis shows that Faster R-CNN led on small/distant **Mapillary** street scenes (`mAP@0.5 = 0.1035` vs. `0.0680`), whereas YOLO11n led on closer **RDD2022 USA** dashcam frames (`mAP@0.5 = 0.4437` vs. `0.3879`) while requiring **15.8× fewer parameters** (`2.60M` vs. `41.30M`) and **30× smaller storage** (`5.26 MB` vs. `158.04 MB`).
2. **(RQ2) Secondary ViT-Small/16 Verification:** On the isolated `180`-crop verifier test benchmark (`150` potholes, `14` manhole covers, `11` repaired patches, `5` cracks), **ViT-Small/16 DINO** achieved **`93.33%` accuracy (`F1 = 0.9605`, `Precision = 0.9481`, `Recall = 0.9733`)**, improving over the capstone **MobileNetV3-Small** verifier (`92.78%` accuracy, `F1 = 0.9571`). When applied end-to-end over detector proposals using validation-tuned thresholds, ViT removed `10/98` (`10.20%`) YOLO11n false positives while retaining `27/28` (`96.43%`) true potholes (lifting YOLO11n precision from `0.2222` to `0.2348`, and boosting RDD2022 USA F1 from `0.4828` to `0.5185` with zero missed true potholes). End-to-end gains across noisy street-wide proposals remained modest because ViT was trained primarily on annotated hard-negative objects rather than low-confidence detector-mined background proposals, highlighting a clear next step.

---

## 2. Dataset Protocol, Splits, and Label Hygiene

All detector experiments share the immutable, leak-free **`curated_v1_exp_f_balanced_50_50`** dataset split (`data/manifests/curated_v1_exp_f_balanced_50_50_manifest.csv`, SHA-256 `05cd103b1c80aa65114b79dd3edc4494ff2544cc23aee4c46ee83077e7a24b9b`) built from the approved North American road sources only:

- **RDD2022 USA (`rdd2022_usa`):** `4,805` approved US frames (`116` positive images, `135` `D40` pothole boxes mapped to class `0: pothole`; `D00`/`D10`/`D20` crack-only frames treated as reviewed negatives).
- **Local Smartphone (`local_smartphone`):** `154` frames (`38` positive, `90` pothole boxes, `116` reviewed negatives). All local footage was confined to `train` for domain adaptation and privacy preservation.
- **Local Dashcam (`local_dashcam`):** `198` frames (`84` positive, `224` pothole boxes, `114` reviewed negatives). Confined strictly to `train`.
- **Mapillary (`mapillary`):** `838` frames (`269` positive, `917` pothole boxes, `569` reviewed negatives across `ordinary_background`, `crack`, `shadow`, `manhole_cover`, `repaired_patch`, `road_marking`, `water_reflection`), grouped by Mapillary sequence ID to prevent cross-split leakage.

### Canonical Detector Split (`exp_f_balanced_50_50`, Source-Aware Road ROI @ 960)
| Split | Images | Positive Images | Negative Images | Ground-Truth Potholes | Sources Included |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Train** | 790 | 395 | 395 | 1,086 | `rdd2022_usa`, `local_smartphone`, `local_dashcam`, `mapillary` (50% pos / 40% hard-neg / 10% ord-neg) |
| **Validation** | 148 | 56 | 92 | 128 | `mapillary` (133 imgs / 116 boxes), `rdd2022_usa` (15 imgs / 12 boxes) |
| **Held-Out Test** | 113 | 56 | 57 | 150 | `mapillary` (98 imgs / 138 boxes), `rdd2022_usa` (15 imgs / 12 boxes) |

ROI cropping retained `1,364 / 1,366` boxes (`0` dropped in `val` or `test`). Effective resolution across the dataset leaves `59.5%` of boxes with minimum side `< 16 px` at `960` longest-edge scaling (dominated by distant Mapillary street-view potholes).

### Secondary Verifier Split (`data/processed/verifier/verifier_manifest.csv`, 224×224, `pad_frac=0.15`)
| Split | Total Crops | Pothole Crops | Non-Pothole Crops | Non-Pothole Subcategory Breakdown |
| :--- | ---: | ---: | ---: | :--- |
| **Train** | 2,717 | 1,087 | 1,630 | `crack` (1,284), `repaired_patch` (194), `manhole_cover` (139), `shadow` (12), `road_marking` (1) |
| **Validation** | 221 | 128 | 93 | `repaired_patch` (47), `manhole_cover` (19), `shadow` (17), `crack` (10) |
| **Held-Out Test** | 180 | 150 | 30 | `manhole_cover` (14), `repaired_patch` (11), `crack` (5) |

---

## 3. Experimental Setup & Training Progression

All experiments ran on an **NVIDIA GeForce RTX 4090 (24 GB VRAM)** workstation (`CUDA 12.6`, `PyTorch 2.14.1+cu126`, `Torchvision 0.29.1+cu126`, `Ultralytics 8.4.190`, `timm 1.0.32`, fixed random seed `42`).

1. **Detector 1 — YOLO11n (`models/detector/yolo11n_exp_f.pt`):** Initialized from COCO-pretrained `yolo11n.pt` (verified SHA-256 `0ebbc80d...`), trained with explicit `AdamW(lr0=0.001)`, `imgsz=960`, `batch=16`, `AMP=True`, `mosaic=0.3` (`close_mosaic=15`). Stopped early after `68` epochs (`patience=25`), best weights at **Epoch 43** (`val mAP@0.5 = 0.1820` raw Ultralytics / `0.1772` original-space PR integration at `conf_floor=0.001`).
2. **Detector 2 — Faster R-CNN ResNet-50-FPN (`models/detector/fasterrcnn_exp_f.pt`):** Implemented via `src/detector/faster_rcnn.py` (`torchvision.models.detection.fasterrcnn_resnet50_fpn`, COCO-pretrained weights, `FastRCNNPredictor` adapted to `2` classes: `0=background`, `1=pothole`, longest edge scaled to `960`). Trained on identical `train`/`val` YOLO-converted splits (`AdamW(lr=1e-4, weight_decay=1e-4)`, `batch=8`, `AMP=True`). Training loss decreased steadily (`0.2167 -> 0.0795` across `17` epochs before early stopping, `patience=10`), peaking at **Epoch 7** (`val mAP@0.5 = 0.1420`, `val mAP@0.5:0.95 = 0.0461`).
3. **Secondary Classifier — ViT-Small/16 DINO (`models/verifier/vit_small_dino_v1.pt`):** Initialized from `timm` checkpoint `vit_small_patch16_224.dino` (`384`-d linear binary head), sharing exact `extract_padded_crop(..., pad_frac=0.15)` and `preprocess_crop_for_verifier(..., target_size=224)` logic with `MobileNetV3-Small`.
   - **Stage 1 (Frozen Backbone, 8 epochs, `lr_head=1e-3`):** Peaked at Epoch 6 with `val_loss=0.1486`, `val_accuracy=0.9548`, **`val_f1=0.9609`** (`[[88, 5], [5, 123]]`).
   - **Stage 2 (Last 4 Transformer Blocks Unfrozen, 8 epochs, `lr_backbone=5e-5`):** Retained Stage 1 checkpoint because Stage 2 did not exceed Stage 1 validation F1.
4. **Validation-Only Threshold Selection:** Using exclusively the `148`-image validation split (`det_conf` swept over `[0.10..0.90]`, `vit_thresh` over `[0.20..0.90]`), operating thresholds were locked to:
   - `YOLO11n`: `det_conf = 0.20`, `vit_thresh = 0.70`
   - `Faster R-CNN`: `det_conf = 0.80`, `vit_thresh = 0.90` (shared `vit_thresh = 0.70` also evaluated in controlled ablation `(D')`).

---

## 4. Controlled 4-Way Held-Out Test Results (`113` Images, `150` Potholes)

### 4.1 Overall Comparison (`evaluate_comparison.py`)
All `mAP@0.5` and `mAP@0.5:0.95` scores integrate the continuous confidence-ranked PR curve down to `conf_floor = 0.001` at `IoU = 0.50` (`IoU = 0.50:0.95`) in original uncropped image coordinates.

| Configuration | Det Conf / ViT Thresh | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | FP / img | TP / FP / FN | Latency (ms/img) | Params / Size |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **(A) YOLO11n alone** | `0.20` / — | 0.1074 | 0.0354 | 0.2222 | 0.1867 | 0.2029 | 0.8673 | 28 / 98 / 122 | 145.9 | 2.60M / 5.26 MB |
| **(B) Faster R-CNN alone** | `0.80` / — | **0.1115** | **0.0385** | 0.2194 | **0.2267** | **0.2230** | 1.0708 | 34 / 121 / 116 | **121.3** | 41.30M / 158.04 MB |
| **(C) YOLO11n + ViT-Small/16** | `0.20` / `0.70` | 0.0971 | 0.0318 | **0.2348** | 0.1800 | 0.2038 | **0.7788** | 27 / 88 / 123 | 155.4 | 24.27M / 87.96 MB |
| **(D) Faster R-CNN + ViT-Small/16** | `0.80` / `0.90` | 0.1058 | 0.0368 | 0.2215 | 0.2200 | 0.2207 | 1.0265 | 33 / 116 / 117 | 132.6 | 62.97M / 240.74 MB |
| *(D') FRCNN + ViT (shared `0.70`)* | `0.80` / `0.70` | *0.1103* | *0.0382* | *0.2237* | *0.2267* | ***0.2252*** | *1.0442* | *34 / 118 / 116* | *132.6* | *62.97M / 240.74 MB* |

![4-Way Held-Out Test Metrics](visuals/comparison_4way_metrics.png)

### 4.2 ViT False-Detection Removal vs. True-Pothole Retention
| Pipeline | Baseline Detector TP / FP | False Detections Removed by ViT | True Potholes Rejected by ViT | FP Suppression Rate | TP Retention Rate |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **(C) YOLO11n + ViT (`0.70`)** | 28 / 98 | 10 / 98 | 1 / 28 | 10.20% | 96.43% |
| **(D) Faster R-CNN + ViT (`0.90`)** | 34 / 121 | 4 / 121 | 2 / 34 | 3.31% | 94.12% |
| **(D') Faster R-CNN + ViT (`0.70`)** | 34 / 121 | 3 / 121 | 0 / 34 | 2.48% | **100.00%** |

![ViT Precision-Recall Tradeoff](visuals/vit_precision_recall_tradeoff.png)

### 4.3 Source-Stratified Held-Out Test Breakdown (`Mapillary` vs. `RDD2022 USA`)
Because `Mapillary` (`98` images, `138` mostly distant tiny potholes) and `RDD2022 USA` (`15` images, `12` closer dashcam potholes) exhibit sharply different object pixel scales, per-source reporting explains the pooled metric behavior cleanly:

| Configuration | `mapillary` mAP@0.5 | `mapillary` P / R / F1 | `rdd2022_usa` mAP@0.5 | `rdd2022_usa` P / R / F1 |
| :--- | ---: | :---: | ---: | :---: |
| **(A) YOLO11n alone** | 0.0680 | 0.1927 / 0.1522 / 0.1700 | 0.4437 | 0.4118 / 0.5833 / 0.4828 |
| **(B) Faster R-CNN alone** | **0.1035** | 0.2000 / **0.2029** / **0.2014** | 0.3879 | 0.4000 / 0.5000 / 0.4444 |
| **(C) YOLO11n + ViT-Small/16** | 0.0659 | 0.2000 / 0.1449 / 0.1681 | **0.4608** | **0.4667** / **0.5833** / **0.5185** |
| **(D) Faster R-CNN + ViT-Small/16** | 0.0985 | **0.2015** / 0.1957 / 0.1985 | 0.3793 | 0.4000 / 0.5000 / 0.4444 |

### 4.4 Standalone Crop Verifier Comparison (`180` Held-Out Test Crops)
| Verifier Model | Val Acc / F1 (221) | Test Acc / F1 (180) | Test P / R | Pothole (150) | Manhole (14) | Repaired Patch (11) | Crack (5) | ms / crop |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **MobileNetV3-Small (`verifier_v2`)** | 0.9321 / 0.9416 | 0.9278 / 0.9571 | 0.9477 / 0.9667 | 145/150 | 11/14 | **6/11** | 5/5 | **8.39** |
| **ViT-Small/16 DINO (`vit_small_dino_v1`)** | **0.9548 / 0.9609** | **0.9333 / 0.9605** | **0.9481 / 0.9733** | **146/150** | **12/14** | 5/11 | 5/5 | 9.41 |

![Verifier Architecture Comparison](visuals/verifier_architecture_comparison.png)

---

## 5. Qualitative Error Analysis & Discussion

![Qualitative Hard Negative Comparison](visuals/qualitative_hard_negatives.png)

1. **Shadows (Row 1 — `mapillary_1861656914774555`):** Both detectors triggered false positives over dark pavement shadows (`YOLO11n det=0.41`, `Faster R-CNN det=0.81`). The shared **ViT-Small/16** verifier suppressed both (`vit=0.41` and `vit=0.22` respectively) because road shadow crops lack internal aggregate fracture edges.
2. **Repaired Patches (Row 2 — `mapillary_195922569150593`) & Manhole Covers (Row 3 — `mapillary_1831038530801214`):** Both detectors frequently fire on dark asphalt seams or manhole boundaries. On `180` well-framed ground-truth crops, `ViT-Small/16` rejects `12/14` manhole covers (`85.7%`) and `5/5` cracks (`100%`), whereas `repaired_patch` remains the hardest category (`5/11 = 45.5%` for ViT; `6/11 = 54.5%` for MobileNetV3-Small). On arbitrary detector proposals (`Row 2` Faster R-CNN `det=0.84/0.89`, `Row 3` `det=0.22/0.90`), ViT assigned high pothole probability (`0.98–1.00`) to small, tight utility-cover and patch-edge boxes.
3. **Positive Localization (Row 4 — `mapillary_824782105060562`):** Both detectors detect the primary foreground pothole (`YOLO det=0.26`, `Faster R-CNN det=0.81`) and `ViT` retains both at `vit=1.00`, while distant pavement distress behind it generates overlapping false positives.
4. **Detector Probability Calibration & Domain Shift:** Faster R-CNN produced `12.60 FP/img` at default `conf=0.25` (`1,865` validation FPs) versus `0.36 FP/img` for YOLO11n (`53` FPs), requiring a high `0.80` score cutoff tuned on validation. Conversely, once calibrated to `0.80`, Faster R-CNN delivered slightly faster single-image GPU inference (`121.3 ms` including preprocessing vs. `145.9 ms` Ultralytics wrapper) and stronger small-object recall on Mapillary (`20.29%` vs. `15.22%`). Note also that ViT adds `< 12 ms/img` at deployment operating thresholds because only `1–2` boxes per image exceed `det_conf`.

---

## 6. Key Limitations & Reproducibility Commands

1. **Verifier Training Pool Gap:** `vit_small_dino_v1` achieved `96.05%` F1 on curated object crops, yet removed only `3.3%–10.2%` of raw detector FPs in open-set evaluation because `verifier_manifest.csv` did not include low-IoU background proposals mined from `Faster R-CNN` or `YOLO11n` on the training set. Mining training-set detector FPs (`scripts/mine_hard_negatives.py`) into ViT training is the single highest-leverage improvement without collecting new data.
2. **Small Distant Objects in Mapillary:** Nearly `60%` of ground-truth potholes shrink below `16 px` min side at `960 px`; horizontal ROI tiling or `1280 px` scaling (explored separately in capstone `exp_c`/`exp_d`) remains beneficial for small defects.

### Reproduce Exactly from Project Root
```powershell
# 1. Stage canonical curated_v1_exp_f_balanced_50_50 split
.venv\Scripts\python.exe scripts/prepare_dataset.py --experiment exp_f_balanced_50_50

# 2. Train Detector 1 (YOLO11n) & Detector 2 (Faster R-CNN ResNet-50-FPN)
.venv\Scripts\python.exe scripts/train_detector.py --model models/detector/yolo11n.pt --experiment-name yolo11n_exp_f_roi_960 --experiment-profile exp_f_balanced_50_50 --output models/detector/yolo11n_exp_f.pt --epochs 100 --patience 25 --batch 16 --imgsz 960 --optimizer AdamW --lr0 0.001 --seed 42
.venv\Scripts\python.exe scripts/train_faster_rcnn.py --experiment-name fasterrcnn_exp_f_960 --experiment-profile exp_f_balanced_50_50 --output models/detector/fasterrcnn_exp_f.pt --epochs 30 --patience 10 --batch 8 --imgsz 960 --lr 1e-4 --seed 42

# 3. Train ViT-Small/16 DINO Secondary Verifier
.venv\Scripts\python.exe -m src.verifier.train --architecture vit_small_patch16_224_dino --output models/verifier/vit_small_dino_v1.pt --epochs-frozen 8 --epochs-finetune 8 --finetune-blocks 4 --lr-head 1e-3 --lr-backbone 5e-5 --batch-size 32 --seed 42

# 4. Run validation threshold tuning + locked 4-way held-out test evaluation & figures
.venv\Scripts\python.exe scripts/evaluate_comparison.py
.venv\Scripts\python.exe scripts/generate_comparison_figures.py
```
