"""Safe permanent cleanup utilities for unreviewed Mapillary segments.

Verifies that rejected images are never referenced by human-reviewed annotations,
protected splits/manifests, historical experiments, or other segments before deleting
all image-specific artifacts and pruning shared manifest entries atomically.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".part", delete=False) as tf:
        tmp = Path(tf.name)
        tf.write(text)
    os.replace(tmp, path)


def collect_protected_references(project_root: Path, *, target_segment: str = "segment_004") -> dict[str, set[str]]:
    """Collect image IDs (raw numeric/string IDs without prefixes) referenced by protected assets."""
    protected: dict[str, set[str]] = {
        "reviewed_annotations": set(),
        "other_segments": set(),
        "curated_or_splits": set(),
        "evaluations_or_predictions": set(),
        "database_records": set(),
    }

    # 1. Existing reviewed annotations + labels across Mapillary metadata
    meta_dir = project_root / "data" / "annotated" / "mapillary" / "metadata"
    if meta_dir.is_dir():
        for p in meta_dir.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            raw_id = p.stem.replace("mapillary_", "").replace("mly_", "")
            if d.get("segment") != target_segment:
                protected["other_segments"].add(raw_id)
            if d.get("review_status") == "reviewed" or d.get("ground_truth_verified"):
                protected["reviewed_annotations"].add(raw_id)

    labels_dir = project_root / "data" / "annotated" / "mapillary" / "labels"
    if labels_dir.is_dir():
        for p in labels_dir.glob("*.txt"):
            raw_id = p.stem.replace("mapillary_", "").replace("mly_", "")
            protected["reviewed_annotations"].add(raw_id)

    # 2. Other raw Mapillary segments
    mapillary_raw = project_root / "data" / "raw" / "mapillary"
    if mapillary_raw.is_dir():
        for seg_dir in mapillary_raw.iterdir():
            if not seg_dir.is_dir() or seg_dir.name == target_segment:
                continue
            img_dir = seg_dir / "images"
            if img_dir.is_dir():
                for img in img_dir.glob("*"):
                    if img.is_file():
                        protected["other_segments"].add(img.stem)

    # 3. Protected manifests & splits (curated_v1, master_manifest, detector_splits, dataset_summary)
    skip_manifests = {"mapillary_segment_004_ai_proposals.json"}
    for sub in ("data/manifests", "data/splits"):
        root = project_root / sub
        if not root.is_dir():
            continue
        for f in root.rglob("*"):
            if not f.is_file() or f.name in skip_manifests or f.suffix not in {".csv", ".json"}:
                continue
            if f.suffix == ".csv":
                try:
                    with f.open(encoding="utf-8", newline="") as fh:
                        for row in csv.DictReader(fh):
                            for col in ("image_id", "raw_image_id", "standardized_id"):
                                val = (row.get(col) or "").strip()
                                if val:
                                    protected["curated_or_splits"].add(val.replace("mapillary_", "").replace("mly_", ""))
                except Exception:
                    continue
            else:
                try:
                    txt = f.read_text(encoding="utf-8", errors="ignore")
                    # Store raw text scan helper for exact check later if needed; parse lists of IDs
                    obj = json.loads(txt)
                    if isinstance(obj, dict):
                        for v in obj.values():
                            if isinstance(v, list):
                                for item in v:
                                    if isinstance(item, str):
                                        protected["curated_or_splits"].add(item.replace("mapillary_", "").replace("mly_", ""))
                except Exception:
                    continue

    # 4. Evaluations / predictions
    for sub in ("results/evaluations", "results/predictions"):
        root = project_root / sub
        if root.is_dir():
            for f in root.rglob("*.json"):
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                    if isinstance(obj, dict) and isinstance(obj.get("image_ids"), list):
                        for item in obj["image_ids"]:
                            protected["evaluations_or_predictions"].add(str(item).replace("mapillary_", "").replace("mly_", ""))
                except Exception:
                    continue

    # 5. Active database (events / detections / reviews)
    db_path = project_root / "results" / "pothole_verification.db"
    if db_path.is_file():
        try:
            con = sqlite3.connect(str(db_path))
            for tbl, col in (("events", "full_frame_path"), ("videos", "filepath")):
                try:
                    for (val,) in con.execute(f"SELECT {col} FROM {tbl} WHERE {col} IS NOT NULL"):
                        protected["database_records"].add(Path(str(val)).stem.replace("mapillary_", "").replace("mly_", ""))
                except sqlite3.Error:
                    pass
            con.close()
        except sqlite3.Error:
            pass

    return protected


def permanently_clean_segment(
    *,
    project_root: Path,
    segment_name: str = "segment_004",
    retain_ids: set[str],
    deletion_reasons: dict[str, str],
    clear_transient_sheet_dirs: bool = True,
) -> dict[str, Any]:
    """Permanently delete unreviewed rejected images in `segment_name` and all image-specific artifacts."""
    seg_dir = project_root / "data" / "raw" / "mapillary" / segment_name
    img_dir = seg_dir / "images"
    meta_dir = project_root / "data" / "annotated" / "mapillary" / "metadata"
    labels_dir = project_root / "data" / "annotated" / "mapillary" / "labels"
    vlm_cache_dir = project_root / "results" / "cache" / f"{segment_name}_vlm"
    seg_thumb_dir = project_root / "results" / "cache" / f"{segment_name}_thumbs"
    shared_thumb_dir = project_root / "results" / "cache" / "thumbs"
    roi_preview_dir = project_root / "results" / "cache" / "roi_previews"
    draft_cache_dir = project_root / "results" / "cache" / "annotation_drafts"
    proposals_path = project_root / "data" / "manifests" / f"mapillary_{segment_name}_ai_proposals.json"
    audit_path = project_root / "results" / "cache" / f"{segment_name}_visual_audit.json"
    processed_index_path = project_root / "results" / "cache" / f"{segment_name}_processed_ids.json"

    protected = collect_protected_references(project_root, target_segment=segment_name)
    all_protected = set().union(*protected.values())

    # Discover all candidate IDs in segment_004 (manifest + images + segment metadata)
    manifest_path = seg_dir / "manifest.csv"
    manifest_rows: list[dict[str, str]] = []
    manifest_fields: list[str] = []
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            manifest_fields = list(reader.fieldnames or [])
            manifest_rows = list(reader)

    current_ids: set[str] = {r["image_id"] for r in manifest_rows if r.get("image_id")}
    if img_dir.is_dir():
        for f in img_dir.glob("*.jpg"):
            current_ids.add(f.stem)

    initial_count = len(current_ids)
    # Never delete any protected / human-reviewed image even if caller omitted it
    protected_in_segment = current_ids & all_protected
    effective_retain = set(retain_ids) | protected_in_segment

    to_delete = sorted(iid for iid in current_ids if iid not in effective_retain)

    bytes_reclaimed = 0
    file_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    deleted_records: list[dict[str, str]] = []

    def _unlink(p: Path, kind: str) -> None:
        nonlocal bytes_reclaimed
        if p.is_file():
            try:
                sz = p.stat().st_size
                p.unlink()
                bytes_reclaimed += sz
                file_counts[kind] += 1
            except OSError:
                pass

    for iid in to_delete:
        # Final safety guard: re-check metadata JSON before unlinking
        canon_id = f"mapillary_{iid}"
        meta_json = meta_dir / f"{canon_id}.json"
        if meta_json.is_file():
            try:
                mdoc = json.loads(meta_json.read_text(encoding="utf-8"))
                if mdoc.get("review_status") == "reviewed" or mdoc.get("segment") not in (None, "", segment_name):
                    effective_retain.add(iid)
                    continue
            except Exception:
                pass

        _unlink(img_dir / f"{iid}.jpg", "raw_images")
        _unlink(meta_json, "metadata_jsons")
        _unlink(meta_dir / f"mly_{iid}.json", "legacy_metadata_jsons")
        _unlink(vlm_cache_dir / f"{iid}.json", "vlm_caches")
        _unlink(seg_thumb_dir / f"{canon_id}.jpg", "segment_thumbs")
        _unlink(shared_thumb_dir / f"{canon_id}.jpg", "shared_thumbs")
        _unlink(shared_thumb_dir / f"mly_{iid}.jpg", "shared_thumbs")
        _unlink(draft_cache_dir / f"{canon_id}.json", "draft_caches")
        if roi_preview_dir.is_dir():
            for rp in roi_preview_dir.glob(f"*{iid}*"):
                _unlink(rp, "roi_previews")
        # Only delete label txt if impossible-check confirms it wasn't human-reviewed
        if iid not in protected["reviewed_annotations"]:
            _unlink(labels_dir / f"{canon_id}.txt", "unreviewed_labels")

        rsn = deletion_reasons.get(iid, "rejected_unnecessary_negative")
        reason_counts[rsn] += 1
        deleted_records.append({"image_id": iid, "reason": rsn})

    # Clean transient broad-sheet directories from the rejected 1,137 run
    if clear_transient_sheet_dirs:
        for rel in (
            f"results/cache/{segment_name}_pilot_sheets",
            f"results/cache/{segment_name}_verify_sheets",
            f"results/cache/{segment_name}_rescue_sheets",
            f"results/reports/{segment_name}_previews",
        ):
            dp = project_root / rel
            if dp.is_dir():
                for f in dp.rglob("*"):
                    if f.is_file():
                        bytes_reclaimed += f.stat().st_size
                        file_counts["transient_sheets"] += 1
                shutil.rmtree(dp, ignore_errors=True)

    # Record ALL previously inspected IDs into lightweight processed-ID index (without image pixels)
    prev_processed: dict[str, str] = {}
    if processed_index_path.is_file():
        try:
            prev_processed = json.loads(processed_index_path.read_text(encoding="utf-8"))
        except Exception:
            prev_processed = {}
    for iid in to_delete:
        prev_processed[iid] = f"deleted:{deletion_reasons.get(iid, 'rejected_negative')}"
    for iid in effective_retain:
        prev_processed[iid] = "retained"
    _atomic_write_text(processed_index_path, json.dumps(prev_processed, indent=2, sort_keys=True))

    # Prune shared manifests & metadata CSV ONLY for deleted segment_004 IDs
    retained_set = effective_retain
    deleted_set = {d["image_id"] for d in deleted_records}
    deleted_canon_set = {f"mapillary_{iid}" for iid in deleted_set} | {f"mly_{iid}" for iid in deleted_set}

    if manifest_path.is_file() and manifest_fields:
        kept_rows = [r for r in manifest_rows if r.get("image_id") in retained_set]
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=manifest_path.parent, suffix=".part", delete=False) as tf:
            tmp = Path(tf.name)
            w = csv.DictWriter(tf, fieldnames=manifest_fields)
            w.writeheader()
            w.writerows(kept_rows)
        os.replace(tmp, manifest_path)

    screen_p = seg_dir / "screening_metrics.json"
    if screen_p.is_file():
        sm = json.loads(screen_p.read_text(encoding="utf-8"))
        if isinstance(sm, dict):
            sm_kept = {k: v for k, v in sm.items() if k in retained_set}
            _atomic_write_text(screen_p, json.dumps(sm_kept, indent=2))

    if proposals_path.is_file():
        props = json.loads(proposals_path.read_text(encoding="utf-8"))
        props_kept = {k: v for k, v in props.items() if k not in deleted_canon_set}
        _atomic_write_text(proposals_path, json.dumps(props_kept, indent=2))

    if audit_path.is_file():
        aud = json.loads(audit_path.read_text(encoding="utf-8"))
        aud_kept = {k: v for k, v in aud.items() if k in retained_set}
        _atomic_write_text(audit_path, json.dumps(aud_kept, indent=2))

    ann_csv_path = meta_dir / "annotations.csv"
    if ann_csv_path.is_file():
        with ann_csv_path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            csv_fields = list(reader.fieldnames or [])
            kept_csv = [r for r in reader if r.get("image_id") not in deleted_canon_set]
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=ann_csv_path.parent, suffix=".part", delete=False) as tf:
            tmp = Path(tf.name)
            w = csv.DictWriter(tf, fieldnames=csv_fields)
            w.writeheader()
            w.writerows(kept_csv)
        os.replace(tmp, ann_csv_path)

    # Verify zero orphaned metadata/thumbnails/proposals remain for deleted IDs
    orphans_remaining = 0
    for iid in deleted_set:
        if (img_dir / f"{iid}.jpg").exists() or (meta_dir / f"mapillary_{iid}.json").exists():
            orphans_remaining += 1

    summary = {
        "segment": segment_name,
        "cleaned_at": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "initial_image_count": initial_count,
        "retained_count": len(retained_set & current_ids),
        "protected_reviewed_retained": sorted(protected_in_segment & current_ids),
        "deleted_count": len(deleted_records),
        "deleted_file_counts": dict(file_counts),
        "total_files_deleted": sum(file_counts.values()),
        "bytes_reclaimed": bytes_reclaimed,
        "mb_reclaimed": round(bytes_reclaimed / (1024 * 1024), 2),
        "deletion_reason_counts": dict(reason_counts),
        "orphans_remaining": orphans_remaining,
        "deleted_ids_by_reason": deleted_records,
    }
    report_path = project_root / "results" / "reports" / f"{segment_name}_cleanup_summary.json"
    _atomic_write_text(report_path, json.dumps(summary, indent=2))
    return summary
