# RoadLens Municipal — Platform Architecture & Security Boundaries

## Architectural Decision: React 19 + TypeScript SPA + Starlette Python API

The unified platform serves a dedicated React 19 + TypeScript single-page application (`frontend/dist/`) behind a lightweight Starlette + Uvicorn Python API (`src/api/`) via `scripts/run_platform.py`.

### Why a React + Starlette Layer Instead of Streamlit Alone
1. **Canvas & Touch Performance**: The annotation studio requires pointer capture, cursor-anchored wheel zooming with `passive: false`, Space+drag panning, 8-handle bounding box resizing, and high-DPI `requestAnimationFrame` rendering without full-page server reruns on edits.
2. **Concurrent Operations & Non-Blocking Jobs**: Running long video inspections in a bounded `ThreadPoolExecutor` (`src/api/jobs.py`) backed by SQLite allows inspectors to review reports, check the map, or cancel an active run without tearing down script execution.
3. **Strict Capability & View Separation**: Public contributor workflows, municipal operations triage, and ML research benchmarking have distinct UI complexity, jargon boundaries, and server-side capability guards (`src/api/security.py`).
4. **Reuse of Existing Python Core**: `src/database.py`, `src/annotations.py`, `src/annotation_editor.py`, `src/detector/inference.py`, `src/tracking/event_grouper.py`, `src/verifier/interface.py`, `src/evaluation/matcher.py`, `src/data/validation.py`, and `dashboard/preferences.py` + `dashboard/reports.py` are imported directly with zero duplicated ML logic.

The legacy Streamlit utilities ([dashboard/app.py](file:///Users/sachinshrestha/Projects/pothole-verification/dashboard/app.py) and [dashboard/annotate.py](file:///Users/sachinshrestha/Projects/pothole-verification/dashboard/annotate.py)) are retained strictly as lightweight fallback tools and regression-test compatibility targets. The unified React + Starlette application (`scripts/run_platform.py`) is the **primary RoadLens Municipal interface**.

## Cross-Platform Launch Instructions (macOS & Windows RTX 4090)

### macOS (Apple Silicon / Intel)
```bash
source .venv/bin/activate
python scripts/run_platform.py --host 127.0.0.1 --port 8000
```

### Windows (PowerShell + RTX 4090 GPU Workstation)
```powershell
.\.venv\Scripts\Activate.ps1
python scripts/run_platform.py --host 127.0.0.1 --port 8000
```

> Both platforms default to Experiment C (`models/detector/yolo11n_exp_c.pt`, `960px` Road ROI + horizontal overlap tiling) with automatic MPS / CUDA / CPU selection (`src/api/jobs.py:auto_device`). Missing local checkpoints on laptops trigger descriptive warnings without crashing or fabricating predictions.

## Data & Split Isolation Guarantees
- `data/raw/` and `data/processed/video_frames/` are read-only inputs.
- Frozen training/validation/test manifests (`data/manifests/curated_v1_*`) are never mutated by UI interactions.
- Held-out `test` split items are excluded from active training annotation queues (`include_test_readonly` permits read-only inspection strictly under `research_admin`).
- Public contributions upload to `results/contributions_staging/` and are persisted in SQLite (`contributions` table) separately from detector training sets and municipal operational reports.
- Rejected false positives can be staged into `hard_negative_candidates` for offline review without automatically changing split assignments.

## Prototype Mode vs Production Municipal Deployment Matrix

| Capability | Current Capstone Local Prototype | Required for Municipal Production Deployment |
|---|---|---|
| Authentication | Local workspace role selector (`X-Workspace-Role`, no auth) | Municipal SSO / OIDC (e.g., Entra ID / Okta) with MFA and signed session tokens |
| Authorization | Server capability check per endpoint trusting local header | Cryptographically verified JWT claims / server session RBAC enforced on every API & media call |
| Transport Security | `http://127.0.0.1:8000` loopback | TLS 1.3 termination behind reverse proxy + HSTS + CSP headers |
| Privacy & Redaction | OpenCV Haar plate suggestions + manual masks saved as redacted derivatives | Automated plate/face deep neural detector + mandatory redaction gate + EXIF stripping before object storage |
| GPS / Spatial Data | Extracted only when verified or explicitly entered by staff (`unknown` if absent) | Vehicle GPS telemetry parser + NMEA/GPX track validation + GIS road centerline snapping |
| Background Compute | 1-worker thread pool on SQLite (`inspection_jobs`) | Durable task queue (Celery/RQ/Cloud Run Jobs) + PostgreSQL/PostGIS + S3/GCS signed media URLs |
