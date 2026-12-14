# Reducing False Pothole Reports from Smartphone & Dashcam Video via Visual Verification

A two-stage computer vision pipeline and inspection workspace for road pothole detection, tracking, and false-positive suppression:
1. **Stage 1 — Detector (YOLO11 / YOLO26):** Road-focused ROI and optional horizontal-overlap tiled pothole detection (`class 0: pothole`) calibrated for small pavement defects.
2. **Stage 2 — Tracking & Visual Verifier (BoT-SORT + MobileNetV3-Small):** Merges overlapping tile predictions in original-frame coordinates before BoT-SORT tracking, enforces temporal sightings (Policy B), and classifies `224x224` (`15%` context-padded) candidate crops against common road false positives (`crack`, `repaired_patch`, `manhole_cover`, `shadow`, `road_marking`).

---

## Approved Data Sources

The active repository exclusively uses three US/local road data sources:
1. **RDD2022 USA (`rdd2022_usa`):** United States subset of RDD2022 (`D40` mapped to class `0: pothole`; `D00`/`D10`/`D20` crack boxes retained for hard-negative mining and verifier training).
2. **Local Footage (`local/smartphone`, `local/dashcam`):** Locally recorded smartphone and dashcam videos/frames.
3. **Mapillary (`mapillary`):** Locally relevant US road imagery collected via the Mapillary API (`scripts/collect_mapillary.py`, `scripts/collect_mapillary_segment.py`).

---

## Repository Structure

```text
pothole-verification/
├── configs/                 # Portable YAML configs (detector, verifier, training, inference, tracking)
├── data/
│   ├── raw/                 # Untouched original images, videos, and XMLs (ignored in Git)
│   ├── annotated/           # Reviewed YOLO labels (.txt) and metadata (.csv/.json); images ignored in Git
│   ├── processed/           # Reproducible detector & verifier splits (ignored in Git)
│   ├── manifests/           # Master manifest & frozen curated_v1_exp_* snapshots
│   └── splits/              # Split definitions and dataset_summary.json
├── src/
│   ├── api/                 # Starlette REST API backend for RoadLens Municipal
│   ├── data/                # Curation pipeline, assisted triage proposals, validation, and reports
│   ├── detector/            # Shared ROI/tiled YOLO inference and video frame sampling
│   ├── verifier/            # MobileNetV3-Small interface, 15%-context preprocessing, and training
│   ├── tracking/            # BoT-SORT candidate event grouping (ROI + tiled NMS before tracking)
│   ├── preprocessing/       # Quality checks and source-aware Road ROI / horizontal-tile transforms
│   ├── evaluation/          # Event matching and Policy A/B/C filtering
│   ├── video/               # Annotated H.264 MP4 rendering & review metadata
│   └── utils/               # Centralized portable paths, checkpoint .meta.json helpers, and SQLite DB
├── scripts/                 # Canonical CLI entrypoints (dataset, training, evaluation, inference, platform)
├── dashboard/               # Streamlit inspection & annotation dashboards (RoadLens + annotation_canvas)
├── frontend/                # React 19 + TypeScript web workspace (built bundle in frontend/dist/)
├── models/                  # Checkpoints (.pt ignored) & companion provenance sidecars (.meta.json tracked)
├── runs/                    # Training logs and curves (ignored in Git)
├── results/
│   ├── evaluations/         # Original-space eval JSONs & frame evidence (ignored in Git)
│   ├── predictions/         # Rendered videos & tracked event JSONs (ignored in Git)
│   └── reports/             # Markdown/JSON dataset quality & experiment comparison reports (tracked)
├── docs/                    # Architecture and safe training workflow documentation
└── tests/                   # Automated unit and integration tests
```

---

## Environment Setup

### Windows (Workstation — NVIDIA RTX 4090)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt
```

### macOS (Apple Silicon / MPS)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
```

### Modal / Cloud GPU
Mount the repository and `configs/` + `data/processed/` into the container and set `POTHOLE_DEVICE=0` (or pass `--device 0`). Copy `.env.example` to `.env` and add `MAPILLARY_ACCESS_TOKEN` before running Mapillary collection scripts.

---

## Core Workflows

### 1. Extract Video Frames & Annotate
```powershell
# Extract candidate frames from a raw video
.venv\Scripts\python.exe scripts/extract_frames.py --video data/raw/local/dashcam/videos/<video>.mp4 --fps 0.33

# Launch the Streamlit annotation workspace (supports pothole, shadow, repaired_patch, manhole, ordinary_road,
# model-assisted triage filters, shadow region filters, Road ROI preview, and license plate redaction)
.venv\Scripts\python.exe -m streamlit run dashboard/annotate.py
```

### 2. Prepare & Validate Controlled Experiment Datasets (`exp_a`–`exp_f`)
All curated profiles enforce source/video/sequence split isolation, freeze immutable `curated_v1_<experiment>_manifest.csv` snapshots under [`data/manifests/`](data/manifests/), and distinguish 2D bounding boxes from verified physical defect IDs (`gt_event_id`) and unverified temporal encounters:
```powershell
# Stage active dataset (e.g., exp_f_tiled_50_50), build 15%-context verifier crops, and generate reports
.venv\Scripts\python.exe scripts/prepare_dataset.py --experiment exp_f_tiled_50_50 --prepare-verifier --report
.venv\Scripts\python.exe scripts/validate_dataset.py
```

### 3. Train Stage 1 Detector (YOLO11 / YOLO26)
[`scripts/train_detector.py`](scripts/train_detector.py) enforces COCO-base initialization (blocking accidental fine-tuned weight chaining unless `--allow-finetuned-init` is passed), explicitly passes `AdamW` + `lr0=0.001` (preventing `optimizer=auto` overrides), and writes a companion `<checkpoint>.meta.json` recording preprocessing profile, `source_rois`, `tile_wide_roi`, frozen manifest checksum, and hyperparameters:
```powershell
# Dry-run check (verifies CUDA device, base weights hash, split counts, and hyperparameters)
.venv\Scripts\python.exe scripts/train_detector.py --dry-run

# Train YOLO11n or YOLO26x on GPU
.venv\Scripts\python.exe scripts/train_detector.py --model models/detector/yolo11n.pt --batch 16 --device 0 --experiment-name yolo11n_exp_f_tiled_960 --output models/detector/yolo11n_exp_f_tiled.pt
.venv\Scripts\python.exe scripts/train_detector.py --model models/detector/yolo26x.pt --batch 8 --device 0 --experiment-name yolo26x_exp_f_tiled_960 --output models/detector/yolo26x_exp_f_tiled.pt
```

### 4. Evaluate Fairly in Original-Image Space
[`scripts/evaluate.py`](scripts/evaluate.py) `--original-space` reads each checkpoint's `.meta.json` and frozen manifest, runs matching `full_frame` / `roi` / `roi_tiled` inference, maps/NMS-merges tile predictions back to uncropped coordinates, computes confidence-ranked `mAP50` and `mAP50-95` down to `conf_floor=0.001` separately from fixed operating-threshold (`conf=0.25`) P/R/F1/FP-per-image, and updates [`results/reports/experiment_comparison.md`](results/reports/experiment_comparison.md):
```powershell
.venv\Scripts\python.exe scripts/evaluate.py --original-space --model models/detector/yolo26x_balanced_v1.pt --split val
```

### 5. Mine Hard Negatives & Train Stage 2 Verifier (MobileNetV3-Small)
```powershell
# Optional: mine additional false-positive crops strictly from the training split
.venv\Scripts\python.exe scripts/mine_hard_negatives.py --model models/detector/yolo26x_balanced_v1.pt

# Dry-run split hygiene verification & two-stage training (head frozen -> fine-tune)
.venv\Scripts\python.exe scripts/train_verifier.py --dry-run
.venv\Scripts\python.exe scripts/train_verifier.py --epochs-frozen 5 --epochs-finetune 10 --batch-size 32 --seed 42
```

### 6. End-to-End Video Inference & Inspection Dashboards
Both [`scripts/analyze_video.py`](scripts/analyze_video.py) and [`dashboard/app.py`](dashboard/app.py) automatically read `.meta.json` from the active detector checkpoint (`configs/inference.yaml`) to apply matching Road ROI / horizontal tiling without double-cropping pre-processed inputs:
```powershell
# CLI video analysis with Stage 1 ROI detector + BoT-SORT + Stage 2 verifier (verifier_v2.pt)
.venv\Scripts\python.exe scripts/analyze_video.py --video data/raw/local/dashcam/videos/<video>.mp4

# Launch Streamlit inspection & review dashboard
.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

---

## Current Benchmark Summary

- **Stage 1 Validation Comparison (Original-Image Space):** See [`results/reports/experiment_comparison.md`](results/reports/experiment_comparison.md). Key evaluated runs (`val` split, `conf_floor=0.001` for mAP, operating `conf=0.25` for P/R/F1):
  - `yolo11n_exp_c.pt` (`roi_tiled @ 960`, `curated_v1` `107`-img val): `mAP50=0.1686`, `mAP50-95=0.0591`, `F1=0.2454` (outperforming `exp_a` `0.1150` and `exp_b` `0.1128`).
  - `yolo26x_balanced_v1.pt` (`exp_f_balanced_50_50`, `roi @ 960`, `148`-img val): `mAP50=0.1703`, `mAP50-95=0.0586`, `P=0.1786`, `R=0.2344`, `F1=0.2027` (`0.9324 FP/img`).
  - `yolo26x_exp_f_tiled.pt` (`exp_f_tiled_50_50`, `roi_tiled @ 960`, `148`-img val): `mAP50=0.1611`, `mAP50-95=0.0508`, **`P=0.4038`**, `R=0.1641`, **`F1=0.2333`** (`0.2095 FP/img`).
- **Stage 2 Verifier (`models/verifier/verifier_v2.pt`, MobileNetV3-Small):**
  - Validation (`221` crops): `Accuracy=0.9321`, `Precision=0.9380`, `Recall=0.9453`, **`F1=0.9416`**.
  - Held-out Test (`180` crops): `Accuracy=0.9278`, `Precision=0.9477`, `Recall=0.9667`, **`F1=0.9571`**.
- **Final Held-Out Test Check (`113` images / `150` GT boxes, `yolo26x_balanced_v1 @ 0.25` + `verifier_v2 @ 0.50`):**
  - Detector `mAP50=0.1057`, `mAP50-95=0.0369`; Two-stage operating point: `TP=36`, `FP=173`, `FN=114`, `Precision=0.1722`, `Recall=0.2400`, `F1=0.2006`.

---

## Automated Tests

Run the test suite before pushing (two Playwright UI specs skip automatically if `playwright` is not installed):
```powershell
.venv\Scripts\python.exe -m pytest tests/ -rs
```

---

## Split Protection & Research Integrity
- Held-out `test` images (`113` images / `150` boxes under `exp_f*`) and protected verifier test crops (`180`) are never used for training, hyperparameter tuning, or hard-negative mining.
- Frames from the same driving session or Mapillary sequence remain within a single split.
- Unreviewed or `uncertain` frames are excluded and never treated as negative examples.

---

## Unified Web Platform (`RoadLens Municipal`)

This repository also includes a Starlette REST API (`src/api/`) and React 19 + TypeScript workspace (`frontend/`).

```powershell
# Build frontend bundle (optional if frontend/dist is already up to date)
cd frontend && npm install && npm run build && cd ..

# Launch unified platform server on http://127.0.0.1:8000
.venv\Scripts\python.exe scripts/run_platform.py --host 127.0.0.1 --port 8000
```

See [docs/PLATFORM_ARCHITECTURE.md](docs/PLATFORM_ARCHITECTURE.md) and [docs/safe_training_workflow.md](docs/safe_training_workflow.md) for architecture and training workflow notes.
