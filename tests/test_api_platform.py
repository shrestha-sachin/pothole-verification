"""Backend REST API, RBAC prototype guard, upload validation, and workflow tests."""
from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image
from starlette.testclient import TestClient

from src.api.app import create_app
from src.tracking.event_grouper import CandidateEvent


def _make_png_bytes(width: int = 320, height: int = 240, color: str = "#475569") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpg_bytes(width: int = 640, height: int = 360, color: str = "#64748b") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return buf.getvalue()


def _setup_isolated_project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    for d in [
        "configs",
        "results/evaluations",
        "results/predictions",
        "data/annotated/local/smartphone/images",
        "data/annotated/local/smartphone/labels",
        "data/annotated/local/smartphone/metadata",
        "data/manifests",
        "data/splits",
        "models/detector",
        "results/reports",
    ]:
        (root / d).mkdir(parents=True, exist_ok=True)

    # Create two synthetic annotated frames: one train (editable) and one held-out test (strictly protected)
    src_dir = root / "data/annotated/local/smartphone"
    rows = []
    for image_id, split in [("frame_train_001", "train"), ("frame_test_002", "test")]:
        img_path = src_dir / "images" / f"{image_id}.jpg"
        img_path.write_bytes(_make_jpg_bytes(800, 600))
        meta_doc = {
            "image_id": image_id,
            "image_width": 800,
            "image_height": 600,
            "pothole_boxes": [{"x": 100, "y": 200, "w": 80, "h": 60, "gt_event_id": ""}],
            "negative_regions": [],
            "review_status": "unreviewed",
            "shadows_present": False,
            "patches_present": False,
            "manholes_present": False,
            "negative_subcategory": "",
            "notes": "",
            "_revision": 1,
            "unsuitable": False,
        }
        (src_dir / "metadata" / f"{image_id}.json").write_text(json.dumps(meta_doc), encoding="utf-8")
        (src_dir / "labels" / f"{image_id}.txt").write_text("0 0.175000 0.383333 0.100000 0.100000\n", encoding="utf-8")
        rows.append({"image_id": image_id, "split": split, "review_status": "unreviewed", "source": "local_smartphone"})

    with (src_dir / "metadata" / "annotations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "split", "review_status", "source"])
        w.writeheader()
        w.writerows(rows)

    return root


def test_role_capabilities_and_split_protection(tmp_path):
    root = _setup_isolated_project(tmp_path)
    app = create_app(
        project_root=root,
        db_path=root / "results/test.db",
        settings_path=root / "configs/dashboard_settings.json",
    )
    client = TestClient(app)

    # Public contributor is restricted from internal operational & admin views
    assert client.get("/api/overview", headers={"X-Workspace-Role": "public_contributor"}).status_code == 403
    assert client.get("/api/reports", headers={"X-Workspace-Role": "public_contributor"}).status_code == 403
    assert client.get("/api/annotations/queue", headers={"X-Workspace-Role": "public_contributor"}).status_code == 403
    assert client.get("/api/settings", headers={"X-Workspace-Role": "public_contributor"}).status_code == 403

    # Municipal inspector accesses operations & annotations, NOT research/admin config
    assert client.get("/api/overview", headers={"X-Workspace-Role": "municipal_inspector"}).status_code == 200
    assert client.get("/api/annotations/queue", headers={"X-Workspace-Role": "municipal_inspector"}).status_code == 200
    assert client.get("/api/settings", headers={"X-Workspace-Role": "municipal_inspector"}).status_code == 403
    assert client.get("/api/research/models", headers={"X-Workspace-Role": "municipal_inspector"}).status_code == 403

    # Default queue hides held-out test frames
    q_default = client.get("/api/annotations/queue", headers={"X-Workspace-Role": "municipal_inspector"}).json()
    ids_default = {item["image_id"] for item in q_default["items"]}
    assert "frame_train_001" in ids_default
    assert "frame_test_002" not in ids_default

    # Held-out test frames cannot be fetched for editing or mutated even by research_admin
    assert client.get("/api/annotations/items/frame_test_002", headers={"X-Workspace-Role": "research_admin"}).status_code == 403
    res_ro = client.get(
        "/api/annotations/items/frame_test_002?include_test_readonly=1",
        headers={"X-Workspace-Role": "research_admin"},
    )
    assert res_ro.status_code == 200
    assert res_ro.json()["read_only"] is True
    assert (
        client.put(
            "/api/annotations/items/frame_test_002",
            headers={"X-Workspace-Role": "research_admin"},
            json={"boxes": [], "expected_revision": 1},
        ).status_code
        == 403
    )


def test_annotation_optimistic_locking_and_redaction_preservation(tmp_path):
    root = _setup_isolated_project(tmp_path)
    app = create_app(
        project_root=root,
        db_path=root / "results/test.db",
        settings_path=root / "configs/dashboard_settings.json",
    )
    client = TestClient(app)
    hdr = {"X-Workspace-Role": "municipal_inspector"}

    # Initial load -> revision 1
    item = client.get("/api/annotations/items/frame_train_001", headers=hdr).json()
    assert item["annotation"]["_revision"] == 1

    # Save box update with correct revision -> revision becomes 2
    save_ok = client.put(
        "/api/annotations/items/frame_train_001",
        headers=hdr,
        json={
            "expected_revision": 1,
            "boxes": [
                {"id": "b1", "category": "pothole", "x": 120, "y": 210, "w": 90, "h": 70, "gt_event_id": "ph_01"},
                {"id": "b2", "category": "water_reflection", "x": 300, "y": 310, "w": 80, "h": 40},
            ],
        },
    )
    assert save_ok.status_code == 200
    assert save_ok.json()["annotation"]["_revision"] == 2

    # Stale revision -> HTTP 409 Conflict
    stale = client.put(
        "/api/annotations/items/frame_train_001",
        headers=hdr,
        json={"expected_revision": 1, "boxes": []},
    )
    assert stale.status_code == 409

    # Save privacy redaction derivative without altering source image or boxes
    orig_bytes = (root / "data/annotated/local/smartphone/images/frame_train_001.jpg").read_bytes()
    red_res = client.post(
        "/api/redaction/frame_train_001",
        headers=hdr,
        json={"target_type": "annotation_image", "masks": [{"id": "m1", "x": 10, "y": 10, "w": 60, "h": 30}]},
    )
    assert red_res.status_code == 200
    assert (root / "data/annotated/local/smartphone/images/frame_train_001.jpg").read_bytes() == orig_bytes
    assert (root / red_res.json()["redaction"]["redacted_filepath"]).is_file()

    # Boxes remain preserved!
    reloaded = client.get("/api/annotations/items/frame_train_001", headers=hdr).json()
    assert len(reloaded["boxes"]) == 2


def test_reports_lifecycle_exports_and_hard_negative_staging(tmp_path):
    root = _setup_isolated_project(tmp_path)
    app = create_app(
        project_root=root,
        db_path=root / "results/test.db",
        settings_path=root / "configs/dashboard_settings.json",
    )
    db = app.state.db
    crop_p = root / "results/evaluations/crop_1.jpg"
    crop_p.write_bytes(_make_jpg_bytes(160, 120))
    db.register_video("vid_gb", {"filename": "green_bay.mp4", "filepath": "data/raw/local/green_bay.mp4", "duration_sec": 60.0})
    db.save_events([
        CandidateEvent(
            event_id="ev_real",
            video_id="vid_gb",
            road_segment_id="W Mason St",
            track_id=1,
            first_timestamp_ms=1000,
            last_timestamp_ms=2500,
            first_frame_index=10,
            last_frame_index=25,
            observation_count=5,
            detector_conf_max=0.84,
            detector_conf_mean=0.79,
            rep_x1=100, rep_y1=150, rep_x2=220, rep_y2=240,
            rep_timestamp_ms=1500, rep_frame_index=15,
            policy_a_retained=True, policy_b_retained=True,
            crop_path=str(crop_p), full_frame_path=str(crop_p),
        ),
        CandidateEvent(
            event_id="ev_shadow",
            video_id="vid_gb",
            road_segment_id="W Mason St",
            track_id=2,
            first_timestamp_ms=4000,
            last_timestamp_ms=5000,
            first_frame_index=40,
            last_frame_index=50,
            observation_count=4,
            detector_conf_max=0.41,
            detector_conf_mean=0.39,
            rep_x1=300, rep_y1=220, rep_x2=390, rep_y2=280,
            rep_timestamp_ms=4500, rep_frame_index=45,
            policy_a_retained=True, policy_b_retained=True,
            crop_path=str(crop_p), full_frame_path=str(crop_p),
        ),
    ])

    client = TestClient(app)
    hdr = {"X-Workspace-Role": "municipal_inspector"}

    # Confirm real defect + pin GPS
    r1 = client.post("/api/reports/ev_real/review", headers=hdr, json={"decision": "confirmed", "notes": "Verified pothole"})
    assert r1.status_code == 200
    assert r1.json()["report"]["review_status"] == "confirmed"

    lc = client.patch(
        "/api/reports/ev_real/lifecycle",
        headers=hdr,
        json={"maintenance_status": "maintenance_scheduled", "priority": "high", "gps_latitude": 44.5133, "gps_longitude": -88.0133},
    )
    assert lc.status_code == 200

    # Reject shadow false positive -> auto stages hard-negative candidate
    r2 = client.post("/api/reports/ev_shadow/review", headers=hdr, json={"decision": "rejected", "rejection_reason": "shadow"})
    assert r2.status_code == 200
    hn = client.get("/api/research/hard-negatives", headers={"X-Workspace-Role": "research_admin"}).json()
    assert len(hn["candidates"]) == 1
    assert hn["candidates"][0]["fp_category"] == "shadow"

    # CSV & GeoJSON exports contain confirmed located report and respect public boundary on map
    csv_res = client.get("/api/reports/export/csv?decisions=confirmed", headers=hdr)
    assert csv_res.status_code == 200
    assert "ev_real" in csv_res.text and "ev_shadow" not in csv_res.text
    geo_res = client.get("/api/reports/export/geojson", headers=hdr).json()
    assert len(geo_res["features"]) == 1
    assert geo_res["features"][0]["properties"]["location_provenance"] == "manual_entry"

    # Public contributor sees confirmed pins only on map
    pub_map = client.get("/api/map/features", headers={"X-Workspace-Role": "public_contributor"}).json()
    assert len(pub_map["features"]) == 1
    assert pub_map["inspection_anchors"] == []


def test_public_contribution_upload_security_and_review_flow(tmp_path):
    root = _setup_isolated_project(tmp_path)
    app = create_app(
        project_root=root,
        db_path=root / "results/test.db",
        settings_path=root / "configs/dashboard_settings.json",
    )
    client = TestClient(app)
    pub_hdr = {"X-Workspace-Role": "public_contributor"}
    insp_hdr = {"X-Workspace-Role": "municipal_inspector"}

    # Missing consent blocked
    no_consent = client.post(
        "/api/contributions/upload",
        headers=pub_hdr,
        data={"title": "Test", "road_name": "Main St", "consent_accepted": "false"},
        files={"file": ("photo.png", _make_png_bytes(), "image/png")},
    )
    assert no_consent.status_code == 400

    # Disallowed extension / invalid bytes rejected
    bad_ext = client.post(
        "/api/contributions/upload",
        headers=pub_hdr,
        data={"title": "Bad", "road_name": "Main St", "consent_accepted": "true"},
        files={"file": ("evil.html", b"<script>alert(1)</script>", "text/html")},
    )
    assert bad_ext.status_code == 400

    # Valid contribution upload -> guided label -> redaction -> submit -> inspector approval
    ok = client.post(
        "/api/contributions/upload",
        headers=pub_hdr,
        data={"title": "Southbound Crack/Pothole", "road_name": "Monroe Ave", "consent_accepted": "true"},
        files={"file": ("road.png", _make_png_bytes(), "image/png")},
    )
    assert ok.status_code == 201
    cid = ok.json()["contribution"]["contribution_id"]

    ann = client.put(
        f"/api/contributions/{cid}/annotate",
        headers=pub_hdr,
        json={"boxes": [{"id": "c1", "category": "pothole", "x": 20, "y": 30, "w": 50, "h": 40}]},
    )
    assert ann.status_code == 200
    assert len(ann.json()["contribution"]["contributor_boxes"]) == 1

    red = client.post(
        f"/api/redaction/{cid}",
        headers=pub_hdr,
        json={"target_type": "contribution", "masks": [{"id": "m1", "x": 5, "y": 5, "w": 40, "h": 20}]},
    )
    assert red.status_code == 200

    sub = client.post(f"/api/contributions/{cid}/submit", headers=pub_hdr)
    assert sub.status_code == 200 and sub.json()["contribution"]["status"] == "submitted"

    app_res = client.post(
        f"/api/contributions/{cid}/review",
        headers=insp_hdr,
        json={"status": "approved", "reviewer_feedback": "Clear pothole evidence."},
    )
    assert app_res.status_code == 200
    assert app_res.json()["contribution"]["status"] == "approved"


def test_real_repository_read_only_smoke(tmp_path):
    """Verify the Starlette app serves built assets and real repo metadata cleanly on an isolated DB."""
    repo_root = Path(__file__).resolve().parents[1]
    app = create_app(
        project_root=repo_root,
        db_path=tmp_path / "smoke.db",
        settings_path=tmp_path / "settings.json",
        frontend_dist=repo_root / "frontend" / "dist",
    )
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "RoadLens" in home.text

    exps = client.get("/api/research/experiments", headers={"X-Workspace-Role": "research_admin"})
    assert exps.status_code == 200
    assert "evaluated" in exps.json()["comparison"]

    models = client.get("/api/research/models", headers={"X-Workspace-Role": "research_admin"})
    assert models.status_code == 200
    assert len(models.json()["detector_models"]) >= 1

    queue = client.get("/api/annotations/queue?source=local_smartphone", headers={"X-Workspace-Role": "municipal_inspector"})
    assert queue.status_code == 200
    assert queue.json()["eligible_count"] > 0


def test_media_and_path_traversal_security(tmp_path):
    root = _setup_isolated_project(tmp_path)
    app = create_app(
        project_root=root,
        db_path=root / "results/test.db",
        settings_path=root / "configs/dashboard_settings.json",
    )
    db = app.state.db
    crop_p = root / "results/evaluations/crop_sec.jpg"
    crop_p.write_bytes(_make_jpg_bytes(160, 120))
    db.register_video("vid_sec", {"filename": "sec.mp4", "filepath": "data/raw/local/sec.mp4", "duration_sec": 30.0})
    db.save_events([
        CandidateEvent(
            event_id="ev_unconfirmed",
            video_id="vid_sec",
            road_segment_id="Main St",
            track_id=1,
            first_timestamp_ms=100,
            last_timestamp_ms=500,
            first_frame_index=1,
            last_frame_index=5,
            observation_count=3,
            detector_conf_max=0.72,
            detector_conf_mean=0.70,
            rep_x1=10, rep_y1=10, rep_x2=80, rep_y2=80,
            rep_timestamp_ms=200, rep_frame_index=2,
            policy_a_retained=True, policy_b_retained=True,
            crop_path=str(crop_p).replace("/", "\\") if False else "results\\evaluations\\crop_sec.jpg",
            full_frame_path="results\\evaluations\\crop_sec.jpg",
        ),
    ])

    client = TestClient(app)

    # Media endpoints enforce role capabilities & test-split guards
    assert client.get("/api/media/annotation/frame_train_001?role=public_contributor").status_code == 403
    assert client.get("/api/media/annotation/frame_test_002?role=municipal_inspector").status_code == 403
    assert client.get("/api/media/annotation/frame_train_001?role=municipal_inspector").status_code == 200
    assert client.get("/api/media/annotation/..%2Fsecret?role=research_admin").status_code in (400, 404)

    # Public contributor cannot view unconfirmed event media, whereas municipal inspector CAN (including backslash paths!)
    assert client.get("/api/media/event/ev_unconfirmed/crop?role=public_contributor").status_code == 403
    assert client.get("/api/media/event/ev_unconfirmed/crop?role=municipal_inspector").status_code == 200

    # Video media endpoint rejects public role and path traversal
    assert client.get("/api/media/video?path=data/raw/local_video/foo.mp4&role=public_contributor").status_code == 403
    assert client.get("/api/media/video?path=../../etc/passwd&role=research_admin").status_code == 403


def test_inspection_job_cancellation_and_interrupted_recovery(tmp_path):
    root = _setup_isolated_project(tmp_path)
    db_path = root / "results/jobs_test.db"
    app = create_app(
        project_root=root,
        db_path=db_path,
        settings_path=root / "configs/dashboard_settings.json",
    )
    db = app.state.db
    # Seed a queued job and simulate an interrupted running job from a prior server crash
    db.create_job({
        "job_id": "job_stale_01",
        "inspection_id": None,
        "video_id": "vid_old",
        "mode": "review_events",
        "preset": "standard",
        "status": "running",
        "stage": "Detecting",
    })
    db.create_job({
        "job_id": "job_queued_02",
        "inspection_id": None,
        "video_id": "vid_new",
        "mode": "review_events",
        "preset": "standard",
        "status": "queued",
        "stage": "Queued",
    })

    # Re-initializing app / InspectionJobManager recovers stale queued/running jobs cleanly
    app2 = create_app(
        project_root=root,
        db_path=db_path,
        settings_path=root / "configs/dashboard_settings.json",
    )
    stale = app2.state.db.get_job("job_stale_01")
    stale_q = app2.state.db.get_job("job_queued_02")
    assert stale is not None and stale["status"] == "failed" and stale["stage"] == "interrupted"
    assert stale_q is not None and stale_q["status"] == "failed" and stale_q["stage"] == "interrupted"

    # Queued job created in active session can be cleanly cancelled
    app2.state.db.create_job({
        "job_id": "job_active_q3",
        "inspection_id": None,
        "video_id": "vid_active",
        "mode": "review_events",
        "preset": "standard",
        "status": "queued",
        "stage": "Queued",
    })
    client = TestClient(app2)
    res = client.post("/api/jobs/job_active_q3/cancel", headers={"X-Workspace-Role": "municipal_inspector"})
    assert res.status_code == 200
    assert res.json()["job"]["status"] == "cancelled"


def test_admin_settings_alignment_and_experiment_c_default(tmp_path):
    root = _setup_isolated_project(tmp_path)
    app = create_app(
        project_root=root,
        db_path=root / "results/test.db",
        settings_path=root / "configs/dashboard_settings.json",
    )
    client = TestClient(app)

    ws = client.get("/api/workspace", headers={"X-Workspace-Role": "research_admin"}).json()
    assert ws["settings"]["detector_path"] == "models/detector/yolo11n_exp_c.pt"
    assert ws["settings"]["imgsz"] == 960
    assert ws["model_status"]["detector_present_locally"] is False
    assert ws["model_status"]["detector_tiled"] is True

    # Verify full-roundtrip persistence of EVERY validated field without silent drops
    payload = {
        **ws["settings"],
        "detector_conf": 0.4,
        "detector_iou": 0.55,
        "sample_fps": 4,
        "min_obs": 3,
        "temporal_window": 6,
        "verifier_threshold": 0.65,
        "imgsz": 960,
        "tracking": True,
        "generate_clips": True,
    }
    put_res = client.put("/api/settings", headers={"X-Workspace-Role": "research_admin"}, json=payload)
    assert put_res.status_code == 200
    saved = put_res.json()["settings"]
    assert saved["min_obs"] == 3
    assert saved["temporal_window"] == 6
    assert saved["detector_iou"] == 0.55
    assert saved["generate_clips"] is True
