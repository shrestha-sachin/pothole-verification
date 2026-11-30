"""Tests for Mapillary segment_004 AI draft schema, Studio queue filters, and dataset integrity."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
from starlette.testclient import TestClient

from src.api.app import create_app


def _make_jpg(path: Path, width: int = 1280, height: int = 960) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), "#64748b").save(path, format="JPEG", quality=88)


def _setup_segment_004_workspace(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    for rel in [
        "configs",
        "results/evaluations",
        "results/predictions",
        "data/raw/mapillary/segment_003/images",
        "data/raw/mapillary/segment_004/images",
        "data/annotated/mapillary/metadata",
        "data/annotated/mapillary/labels",
        "data/manifests",
        "data/splits",
        "models/detector",
        "results/reports",
    ]:
        (root / rel).mkdir(parents=True, exist_ok=True)

    # Seed one existing reviewed segment_003 image and two new unreviewed AI-drafted segment_004 images
    _make_jpg(root / "data/raw/mapillary/segment_003/images/100001.jpg")
    _make_jpg(root / "data/raw/mapillary/segment_004/images/200001.jpg")
    _make_jpg(root / "data/raw/mapillary/segment_004/images/200002.jpg")

    docs = [
        (
            "mapillary_100001",
            {
                "image_id": "mapillary_100001",
                "source_filepath": "data/raw/mapillary/segment_003/images/100001.jpg",
                "image_width": 1280,
                "image_height": 960,
                "review_status": "reviewed",
                "pothole_boxes": [],
                "negative_regions": [],
                "_revision": 1,
            },
            {"image_id": "mapillary_100001", "legacy_image_id": "mly_100001", "sequence_id": "seq_old", "split": "train", "group_id": "mly_seq_old", "review_status": "reviewed", "pothole_count": "0", "shadows_present": "false", "patches_present": "false", "manholes_present": "false", "negative_subcategory": "ordinary_background"},
        ),
        (
            "mapillary_200001",
            {
                "image_id": "mapillary_200001",
                "source_filepath": "data/raw/mapillary/segment_004/images/200001.jpg",
                "image_width": 1280,
                "image_height": 960,
                "segment": "segment_004",
                "city": "Chicago",
                "state": "IL",
                "annotation_source": "ai_generated",
                "model_name": "grok-4.20-0309-non-reasoning",
                "model_version": "vlm-tiled-roi-v1",
                "triage_bucket": "strong_pothole_candidate",
                "requires_manual_localization": False,
                "review_status": "unreviewed",
                "pothole_boxes": [],
                "negative_regions": [],
                "draft_ai_boxes": [
                    {
                        "id": "ai_200001_0",
                        "category": "pothole",
                        "x": 400,
                        "y": 600,
                        "w": 110,
                        "h": 60,
                        "confidence": None,
                        "annotation_source": "ai_generated",
                    }
                ],
                "quality_flags": [],
                "_revision": 1,
            },
            {"image_id": "mapillary_200001", "legacy_image_id": "mly_200001", "sequence_id": "seq_chi", "split": "candidate", "group_id": "mly_seq_chi", "review_status": "unreviewed", "pothole_count": "0", "shadows_present": "false", "patches_present": "false", "manholes_present": "false", "negative_subcategory": ""},
        ),
        (
            "mapillary_200002",
            {
                "image_id": "mapillary_200002",
                "source_filepath": "data/raw/mapillary/segment_004/images/200002.jpg",
                "image_width": 1280,
                "image_height": 960,
                "segment": "segment_004",
                "city": "Milwaukee",
                "state": "WI",
                "annotation_source": "ai_generated",
                "model_name": "grok-4.20-0309-non-reasoning",
                "model_version": "vlm-tiled-roi-v1",
                "triage_bucket": "shadow_candidate",
                "requires_manual_localization": False,
                "review_status": "unreviewed",
                "shadows_present": True,
                "pothole_boxes": [],
                "negative_regions": [],
                "draft_ai_boxes": [
                    {
                        "id": "ai_200002_0",
                        "category": "shadow",
                        "x": 200,
                        "y": 540,
                        "w": 220,
                        "h": 80,
                        "confidence": None,
                        "annotation_source": "ai_generated",
                    }
                ],
                "quality_flags": ["low_sharpness_warn"],
                "_revision": 1,
            },
            {"image_id": "mapillary_200002", "legacy_image_id": "mly_200002", "sequence_id": "seq_mke", "split": "candidate", "group_id": "mly_seq_mke", "review_status": "unreviewed", "pothole_count": "0", "shadows_present": "true", "patches_present": "false", "manholes_present": "false", "negative_subcategory": "shadow"},
        ),
    ]

    csv_rows = []
    for iid, doc, row in docs:
        (root / f"data/annotated/mapillary/metadata/{iid}.json").write_text(json.dumps(doc), encoding="utf-8")
        csv_rows.append(row)

    with (root / "data/annotated/mapillary/metadata/annotations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    return root


def test_segment_004_filters_and_ai_draft_workflow(tmp_path: Path):
    root = _setup_segment_004_workspace(tmp_path)
    app = create_app(
        project_root=root,
        db_path=root / "results/test.db",
        settings_path=root / "configs/dashboard_settings.json",
    )
    client = TestClient(app)
    hdr = {"X-Workspace-Role": "municipal_inspector"}

    # Segment filter isolates segment_004 cleanly
    q_seg4 = client.get("/api/annotations/queue?source=mapillary&segment=segment_004", headers=hdr).json()
    assert q_seg4["total"] == 2
    assert set(q_seg4["segments"]) == {"segment_003", "segment_004"}
    assert set(q_seg4["cities"]) == {"Chicago, IL", "Milwaukee, WI"}

    # City/State + Triage filters
    q_chi = client.get("/api/annotations/queue?segment=segment_004&city_state=Chicago%2C+IL&triage=strong_pothole_candidate", headers=hdr).json()
    assert [i["image_id"] for i in q_chi["items"]] == ["mapillary_200001"]

    q_shd = client.get("/api/annotations/queue?segment=segment_004&triage=shadows", headers=hdr).json()
    assert [i["image_id"] for i in q_shd["items"]] == ["mapillary_200002"]

    q_ai = client.get("/api/annotations/queue?annotation_source=ai_generated", headers=hdr).json()
    assert q_ai["total"] == 2

    # Unreviewed AI draft has empty human pothole_boxes and exposes AI drafts without fabricated confidence
    detail = client.get("/api/annotations/items/mapillary_200001", headers=hdr).json()
    assert detail["boxes"] == []
    assert len(detail["ai_drafts"]) == 1
    assert detail["ai_drafts"][0]["confidence"] is None
    assert detail["annotation"]["review_status"] == "unreviewed"
    assert not (root / "data/annotated/mapillary/labels/mapillary_200001.txt").exists()

    # Human acceptance/review writes canonical label & transitions annotation_source to human_reviewed
    rev = client.post(
        "/api/annotations/items/mapillary_200001/review",
        headers=hdr,
        json={
            "review_status": "reviewed",
            "expected_revision": 1,
            "boxes": [{"id": "acc_1", "category": "pothole", "x": 402, "y": 602, "w": 108, "h": 58}],
        },
    )
    assert rev.status_code == 200
    assert rev.json()["annotation"]["annotation_source"] == "human_reviewed"
    assert rev.json()["annotation"]["ai_draft_source"] == "ai_generated"
    assert (root / "data/annotated/mapillary/labels/mapillary_200001.txt").is_file()


def test_safe_permanent_cleanup_and_orphan_protection(tmp_path: Path):
    import numpy as np
    from src.data.pothole_first_collector import screen_road_bytes, verify_and_refine_pothole_boxes
    from src.data.segment_cleanup import collect_protected_references, permanently_clean_segment

    root = _setup_segment_004_workspace(tmp_path)
    # Mark mapillary_200001 as human-reviewed so cleanup refuses to delete it even if omitted from retain_ids
    m1_path = root / "data/annotated/mapillary/metadata/mapillary_200001.json"
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    m1["review_status"] = "reviewed"
    m1_path.write_text(json.dumps(m1), encoding="utf-8")

    # Seed manifest.csv, screening_metrics, vlm cache, thumbs, and proposals for both 200001 and 200002
    with (root / "data/raw/mapillary/segment_004/manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "filename", "city", "state"])
        w.writeheader()
        w.writerow({"image_id": "200001", "filename": "images/200001.jpg", "city": "Chicago", "state": "IL"})
        w.writerow({"image_id": "200002", "filename": "images/200002.jpg", "city": "Milwaukee", "state": "WI"})

    (root / "results/cache/segment_004_vlm").mkdir(parents=True, exist_ok=True)
    (root / "results/cache/thumbs").mkdir(parents=True, exist_ok=True)
    for iid in ("200001", "200002"):
        (root / f"results/cache/segment_004_vlm/{iid}.json").write_text("{}", encoding="utf-8")
        (root / f"results/cache/thumbs/mapillary_{iid}.jpg").write_bytes(b"thumb")
    (root / "data/manifests/mapillary_segment_004_ai_proposals.json").write_text(
        json.dumps({"mapillary_200001": {"segment": "segment_004"}, "mapillary_200002": {"segment": "segment_004"}}),
        encoding="utf-8",
    )

    refs = collect_protected_references(root, target_segment="segment_004")
    assert "100001" in refs["other_segments"]
    assert "200001" in refs["reviewed_annotations"]

    # Retain empty set explicitly -> reviewed 200001 must still be protected, unreviewed 200002 permanently deleted
    summary = permanently_clean_segment(
        project_root=root,
        segment_name="segment_004",
        retain_ids=set(),
        deletion_reasons={"200002": "excess_negative_shadow_candidate"},
    )
    assert summary["deleted_count"] == 1
    assert summary["orphans_remaining"] == 0
    assert (root / "data/raw/mapillary/segment_004/images/200001.jpg").is_file()
    assert not (root / "data/raw/mapillary/segment_004/images/200002.jpg").exists()
    assert not (root / "data/annotated/mapillary/metadata/mapillary_200002.json").exists()
    assert not (root / "results/cache/segment_004_vlm/200002.json").exists()
    assert not (root / "results/cache/thumbs/mapillary_200002.jpg").exists()
    # segment_003 and annotations.csv preserved for remaining items
    assert (root / "data/raw/mapillary/segment_003/images/100001.jpg").is_file()
    props_after = json.loads((root / "data/manifests/mapillary_segment_004_ai_proposals.json").read_text(encoding="utf-8"))
    assert "mapillary_200002" not in props_after and "mapillary_200001" in props_after

    # Coordinate verification & Null Island geo filter check
    blank = np.full((720, 1280, 3), 115, dtype=np.uint8)
    _, needs_loc = verify_and_refine_pothole_boxes(
        blank,
        [{"category": "pothole", "x": 100, "y": 50, "w": 60, "h": 40, "localizable": True}],
    )
    assert needs_loc is True
    assert screen_road_bytes(b"not_an_image") is None

    # Queue summary check
    app = create_app(project_root=root, db_path=root / "results/test.db", settings_path=root / "configs/dashboard_settings.json")
    q = TestClient(app).get("/api/annotations/queue?source=mapillary&segment=segment_004", headers={"X-Workspace-Role": "municipal_inspector"}).json()
    assert q["total"] == 1
    assert "queue_summary" in q

