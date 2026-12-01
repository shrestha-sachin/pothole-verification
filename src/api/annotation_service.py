"""Canonical annotation, thumbnail caching, AI draft assist, ROI preview, and privacy redaction service."""
from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import cv2
from PIL import Image, ImageDraw

from src import annotations as ann_io
from src.annotation_editor import apply_editor_boxes, editor_boxes, update_inventory
from src.database import Database
from src.preprocessing.roi import DEFAULT_SOURCE_ROIS, apply_roi_crop
from src.utils.config import load_checkpoint_metadata


class RevisionConflictError(Exception):
    """Raised when an annotation edit targets a stale revision."""


class ProtectedSplitError(PermissionError):
    """Raised when attempting to modify a protected held-out test annotation in a training queue."""


class AnnotationService:
    """Thread-safe service managing annotation metadata, drafts, thumbnails, and redaction derivatives."""

    def __init__(self, project_root: Path, db: Database) -> None:
        self.project_root = Path(project_root).resolve()
        self.db = db
        self.annotated_root = self.project_root / "data" / "annotated"
        self.manifests_dir = self.project_root / "data" / "manifests"
        self.cache_dir = self.project_root / "results" / "cache"
        self.thumbs_dir = self.cache_dir / "thumbs"
        self.drafts_dir = self.cache_dir / "annotation_drafts"
        self.redacted_dir = self.project_root / "results" / "redacted"
        self.roi_preview_dir = self.cache_dir / "roi_previews"
        for d in (self.thumbs_dir, self.drafts_dir, self.redacted_dir, self.roi_preview_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._index_cache: Optional[tuple[float, list[dict[str, Any]]]] = None
        self._manifests_cache: Optional[tuple[float, dict, dict, dict]] = None

    def source_dirs(self) -> dict[str, Path]:
        return {
            "local_dashcam": self.annotated_root / "local" / "dashcam",
            "local_smartphone": self.annotated_root / "local" / "smartphone",
            "mapillary": self.annotated_root / "mapillary",
            "rdd2022_usa": self.annotated_root / "rdd2022_usa",
        }

    def invalidate_index(self) -> None:
        self._index_cache = None

    def _load_manifests(self) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        now = time.monotonic()
        if self._manifests_cache and (now - self._manifests_cache[0]) < 30.0:
            return self._manifests_cache[1:]
        master: dict[str, dict] = {}
        excluded: dict[str, dict] = {}
        assisted: dict[str, dict] = {}

        m_path = self.manifests_dir / "master_manifest.csv"
        e_path = self.manifests_dir / "excluded_images.csv"
        a_path = self.manifests_dir / "assisted_proposals.json"
        seg4_path = self.manifests_dir / "mapillary_segment_004_ai_proposals.json"
        if m_path.exists():
            with m_path.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    sid = r.get("source_image_id", "")
                    if sid:
                        master[sid] = r
        if e_path.exists():
            with e_path.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    iid = r.get("image_id", "")
                    if iid:
                        excluded[iid] = r
        if a_path.exists():
            try:
                assisted = json.loads(a_path.read_text(encoding="utf-8"))
            except Exception:
                assisted = {}
        if seg4_path.exists():
            try:
                seg4_props = json.loads(seg4_path.read_text(encoding="utf-8"))
                if isinstance(seg4_props, dict):
                    for k, v in seg4_props.items():
                        assisted.setdefault(k, v)
            except Exception:
                pass
        self._manifests_cache = (now, master, excluded, assisted)
        return master, excluded, assisted

    def _resolve_image_file(self, src_dir: Path, img_id: str, doc: Optional[dict[str, Any]]) -> Optional[Path]:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = src_dir / "images" / f"{img_id}{ext}"
            if cand.is_file():
                return cand
        if doc and doc.get("source_filepath"):
            sf = Path(str(doc["source_filepath"]).replace("\\", "/"))
            resolved = sf if sf.is_absolute() else (self.project_root / sf)
            if resolved.is_file():
                return resolved
        return None

    def list_items(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        if not refresh and self._index_cache and (now - self._index_cache[0]) < 120.0:
            return self._index_cache[1]

        master, excluded, assisted = self._load_manifests()
        rows: list[dict[str, Any]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
        for src_name, src_dir in self.source_dirs().items():
            meta_csv = src_dir / "metadata" / "annotations.csv"
            if not meta_csv.exists():
                continue
            meta_dir = src_dir / "metadata"
            img_dir = src_dir / "images"
            img_map: dict[str, str] = {}
            if img_dir.is_dir():
                with os.scandir(img_dir) as it:
                    for entry in it:
                        if entry.is_file():
                            p = Path(entry.path)
                            if p.suffix.lower() in valid_exts:
                                img_map[p.stem] = p.relative_to(self.project_root).as_posix()
            with meta_csv.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    img_id = (r.get("image_id") or "").strip()
                    if not img_id:
                        continue
                    json_path = meta_dir / f"{img_id}.json"
                    doc: Optional[dict[str, Any]] = None
                    if json_path.is_file():
                        try:
                            doc = json.loads(json_path.read_text(encoding="utf-8"))
                        except Exception:
                            doc = None

                    rel_path = img_map.get(img_id, "")
                    if not rel_path and doc and doc.get("source_filepath"):
                        sf = Path(str(doc["source_filepath"]).replace("\\", "/"))
                        resolved = sf if sf.is_absolute() else (self.project_root / sf)
                        if resolved.is_file():
                            try:
                                rel_path = resolved.relative_to(self.project_root).as_posix()
                            except ValueError:
                                rel_path = str(resolved)
                    img_available = bool(rel_path)

                    split = (r.get("split") or (master.get(img_id, {}).get("split")) or "train").strip().lower()
                    neg_boxes = doc.get("negative_regions", []) if doc else []
                    pos_boxes = doc.get("pothole_boxes", []) if doc else []
                    ap = assisted.get(img_id, {})
                    m_rec = master.get(img_id, {})
                    e_rec = excluded.get(img_id, {})
                    gt_verified = bool(doc.get("ground_truth_verified")) if doc else False
                    has_gt_ids = any(bool(str(b.get("gt_event_id", "")).strip()) for b in pos_boxes)

                    segment = (doc.get("segment") if doc else "") or ap.get("segment", "")
                    if not segment and rel_path and "/mapillary/segment_" in rel_path:
                        for part in Path(rel_path).parts:
                            if part.startswith("segment_"):
                                segment = part
                                break
                    city = (doc.get("city") if doc else "") or ap.get("city", "")
                    state = (doc.get("state") if doc else "") or ap.get("state", "")
                    city_state = f"{city}, {state}".strip(", ") if (city or state) else ""
                    ann_source = (doc.get("annotation_source") if doc else "") or ap.get("annotation_source", "")
                    if not ann_source and ((doc and doc.get("draft_ai_boxes")) or ap.get("boxes")):
                        ann_source = "ai_generated"
                    assist_bucket = ap.get("assist_bucket") or (doc.get("triage_bucket") if doc else "") or ""
                    draft_boxes = ap.get("boxes") or (doc.get("draft_ai_boxes") if doc else []) or []
                    q_flags = ap.get("quality_flags") or (doc.get("quality_flags") if doc else None) or (
                        [m_rec["quality_flags"]] if m_rec.get("quality_flags") else []
                    )

                    rows.append({
                        "image_id": img_id,
                        "source": src_name,
                        "segment": segment,
                        "city": city,
                        "state": state,
                        "city_state": city_state,
                        "annotation_source": ann_source,
                        "model_name": (doc.get("model_name") if doc else "") or ap.get("model_used", ""),
                        "original_filename": (Path(rel_path).name if rel_path else f"{img_id}.jpg"),
                        "filepath": rel_path,
                        "image_available": img_available,
                        "split": split,
                        "group_id": r.get("group_id") or r.get("parent_video") or img_id,
                        "parent_video": r.get("parent_video") or (doc.get("video_id") if doc else "") or "",
                        "sequence_id": r.get("sequence_id") or (doc.get("sequence_id") if doc else "") or "",
                        "captured_iso": (doc.get("captured_iso") if doc else "") or "",
                        "frame_index": r.get("frame_index", ""),
                        "timestamp_ms": r.get("timestamp_ms") or (str(doc.get("timestamp_ms", "")) if doc and "timestamp_ms" in doc else ""),
                        "review_status": (doc.get("review_status") if doc else None) or r.get("review_status", "unreviewed") or "unreviewed",
                        "pothole_count": len(pos_boxes) if doc is not None else int(r.get("pothole_count") or 0),
                        "negative_count": len(neg_boxes),
                        "shadows_present": (doc.get("shadows_present") if doc else r.get("shadows_present", "").lower() == "true"),
                        "patches_present": (doc.get("patches_present") if doc else r.get("patches_present", "").lower() == "true"),
                        "manholes_present": (doc.get("manholes_present") if doc else r.get("manholes_present", "").lower() == "true"),
                        "negative_subcategory": (doc.get("negative_subcategory") if doc else None) or r.get("negative_subcategory", ""),
                        "unsuitable": bool(doc.get("unsuitable")) if doc else False,
                        "ground_truth_verified": gt_verified,
                        "has_gt_event_id": has_gt_ids,
                        "eligible_active_dataset": img_id in master,
                        "excluded_reason": e_rec.get("reason", ""),
                        "assist_bucket": assist_bucket,
                        "assist_max_conf": ap.get("max_conf") if ap.get("max_conf") is not None else 0.0,
                        "assist_box_count": len(draft_boxes),
                        "requires_manual_localization": bool((doc.get("requires_manual_localization") if doc else False) or ap.get("requires_manual_localization")),
                        "geographic_overlap_flag": bool(doc.get("geographic_overlap_flag")) if doc else False,
                        "near_duplicate": bool(ap.get("near_duplicate")) or ("duplicate" in e_rec.get("reason", "")),
                        "quality_flags": q_flags,
                        "laplacian_var": m_rec.get("laplacian_var") or ap.get("laplacian_var") or (doc.get("laplacian_var") if doc else None),
                        "brightness_mean": m_rec.get("brightness_mean") or ap.get("brightness_mean") or (doc.get("brightness_mean") if doc else None),
                        "roi_crop_px": m_rec.get("roi_crop_px", ""),
                        "_src_dir": str(src_dir),
                        "_meta_csv": str(meta_csv),
                    })
        self._index_cache = (now, rows)
        return rows

    def query_queue(
        self,
        *,
        source: str = "all",
        segment: str = "all",
        city_state: str = "all",
        annotation_source: str = "all",
        status: str = "all",
        eligibility: str = "all",
        triage: str = "all",
        search: str = "",
        diversify: bool = True,
        include_test_readonly: bool = False,
        page: int = 1,
        page_size: int = 40,
    ) -> dict[str, Any]:
        rows = self.list_items()
        q = search.strip().lower()
        filtered = []
        for r in rows:
            # Strictly protect held-out test set from training-data annotation queues
            if r["split"] == "test" and not include_test_readonly:
                continue
            if source != "all" and r["source"] != source:
                continue
            if segment != "all" and r.get("segment", "") != segment:
                continue
            if city_state != "all" and r.get("city_state", "") != city_state:
                continue
            if annotation_source == "ai_generated" and not (r.get("annotation_source") == "ai_generated" or r["assist_box_count"] > 0):
                continue
            if annotation_source == "human" and r.get("annotation_source") == "ai_generated":
                continue
            if status != "all" and r["review_status"] != status:
                continue
            if eligibility == "selected" and not r["eligible_active_dataset"]:
                continue
            if eligibility == "train_sources" and (not r["source"].startswith("local") and r["source"] != "mapillary"):
                continue
            if eligibility == "excluded" and not (r["excluded_reason"] or r["review_status"] == "uncertain"):
                continue
            if triage == "available_only" and not r["image_available"]:
                continue
            if triage == "ai_annotated" and not (r.get("annotation_source") == "ai_generated" or r["assist_box_count"] > 0):
                continue
            if triage == "shadows" and not (r["shadows_present"] or r["negative_subcategory"] == "shadow" or r["assist_bucket"] == "shadow_candidate"):
                continue
            if triage == "potential_potholes" and not (
                r["assist_box_count"] > 0
                or r["pothole_count"] > 0
                or r["assist_bucket"] in ("strong_pothole_candidate", "potential_pothole_needs_localization", "high_conf_candidate")
                or r.get("requires_manual_localization")
            ):
                continue
            if triage == "strong_pothole_candidate" and r["assist_bucket"] != "strong_pothole_candidate":
                continue
            if triage == "potential_pothole_needs_localization" and not (r["assist_bucket"] == "potential_pothole_needs_localization" or r.get("requires_manual_localization")):
                continue
            if triage == "model_disagreement" and r["assist_bucket"] != "model_disagreement":
                continue
            if triage == "repaired_patch_candidate" and not (r["patches_present"] or r["assist_bucket"] == "repaired_patch_candidate"):
                continue
            if triage == "manhole_candidate" and not (r["manholes_present"] or r["assist_bucket"] == "manhole_candidate"):
                continue
            if triage == "other_hard_negative" and r["assist_bucket"] != "other_hard_negative":
                continue
            if triage == "no_detected_potholes" and r["assist_bucket"] != "no_detected_potholes":
                continue
            if triage == "high_conf" and r["assist_bucket"] not in ("high_conf_candidate", "strong_pothole_candidate"):
                continue
            if triage == "uncertain_det" and r["assist_bucket"] != "uncertain_detection":
                continue
            if triage == "hard_neg" and r["assist_bucket"] not in (
                "potential_hard_negative",
                "shadow_candidate",
                "repaired_patch_candidate",
                "manhole_candidate",
                "other_hard_negative",
            ):
                continue
            if triage == "quality_warn" and not (r["quality_flags"] or r["assist_bucket"] == "quality_issue"):
                continue
            if triage == "near_dup" and not r["near_duplicate"]:
                continue
            if q:
                hay = " ".join(
                    str(r.get(k, ""))
                    for k in ("image_id", "original_filename", "parent_video", "group_id", "segment", "city_state", "sequence_id")
                ).lower()
                if q not in hay:
                    continue
            filtered.append(r)

        if diversify and filtered:
            by_vid: dict[str, list[tuple[tuple, dict]]] = defaultdict(list)
            bucket_rank = {
                "strong_pothole_candidate": 0,
                "high_conf_candidate": 0,
                "potential_pothole_needs_localization": 1,
                "model_disagreement": 2,
                "uncertain_detection": 3,
                "shadow_candidate": 4,
                "repaired_patch_candidate": 4,
                "manhole_candidate": 4,
                "potential_hard_negative": 4,
                "other_hard_negative": 5,
                "no_detected_potholes": 6,
                "quality_issue": 7,
            }
            for r in filtered:
                pri = (
                    0 if r["image_available"] else 1,
                    1 if r["near_duplicate"] else 0,
                    bucket_rank.get(r["assist_bucket"], 6 if r["assist_box_count"] == 0 else 3),
                    -float(r["assist_max_conf"] or 0.0),
                )
                key = r["parent_video"] or r.get("sequence_id") or r["source"]
                by_vid[key].append((pri, r))
            for k in by_vid:
                by_vid[k].sort(key=lambda x: x[0])
            diversified = []
            vkeys = sorted(by_vid)
            while any(by_vid.values()):
                for k in vkeys:
                    if by_vid[k]:
                        diversified.append(by_vid[k].pop(0)[1])
            filtered = diversified

        total = len(filtered)
        reviewed_total = sum(1 for r in rows if r["review_status"] == "reviewed" and (include_test_readonly or r["split"] != "test"))
        eligible_total = sum(1 for r in rows if include_test_readonly or r["split"] != "test")
        scoped_rows = [r for r in filtered]
        strong_pos_n = sum(
            1
            for r in scoped_rows
            if r.get("assist_bucket") in ("strong_pothole_candidate", "high_conf_candidate")
            and not (r["review_status"] == "reviewed" and r.get("pothole_count", 0) == 0)
        )
        needs_loc_n = sum(
            1
            for r in scoped_rows
            if r.get("assist_bucket") == "potential_pothole_needs_localization"
            and not (r["review_status"] == "reviewed" and r.get("pothole_count", 0) == 0)
        )
        uncertain_n = sum(
            1
            for r in scoped_rows
            if r.get("assist_bucket") == "uncertain_detection"
            and r["review_status"] != "reviewed"
        )
        pos_cands_n = sum(
            1
            for r in scoped_rows
            if r["review_status"] != "reviewed"
            and r.get("assist_bucket") in ("strong_pothole_candidate", "potential_pothole_needs_localization", "high_conf_candidate")
        )
        rev_pos_n = sum(1 for r in scoped_rows if r["review_status"] == "reviewed" and r.get("pothole_count", 0) > 0)
        rev_neg_n = sum(1 for r in scoped_rows if r["review_status"] == "reviewed" and r.get("pothole_count", 0) == 0)
        ret_neg_n = sum(
            1
            for r in scoped_rows
            if r.get("assist_bucket") in (
                "shadow_candidate", "repaired_patch_candidate", "manhole_candidate",
                "other_hard_negative", "no_detected_potholes", "model_disagreement", "potential_hard_negative",
            )
            and r.get("pothole_count", 0) == 0
        )
        out_loc_n = sum(
            1
            for r in scoped_rows
            if r["review_status"] != "reviewed"
            and (r.get("requires_manual_localization") or r.get("assist_bucket") == "potential_pothole_needs_localization")
        )
        pending_rev_n = sum(1 for r in scoped_rows if r["review_status"] != "reviewed")
        source_stats: dict[str, dict[str, int]] = {}
        for r in rows:
            if not include_test_readonly and r["split"] == "test":
                continue
            st = source_stats.setdefault(r["source"], {"total": 0, "reviewed": 0, "available": 0})
            st["total"] += 1
            if r["review_status"] == "reviewed":
                st["reviewed"] += 1
            if r["image_available"]:
                st["available"] += 1
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        return {
            "items": filtered[start:end],
            "total": total,
            "page": page,
            "page_size": page_size,
            "reviewed_count": reviewed_total,
            "eligible_count": eligible_total,
            "queue_summary": {
                "strong_positive_candidates": strong_pos_n,
                "needs_localization": needs_loc_n,
                "uncertain_candidates": uncertain_n,
                "positive_candidates": pos_cands_n,
                "reviewed_positives": rev_pos_n,
                "reviewed_negatives": rev_neg_n,
                "retained_negatives": ret_neg_n,
                "outstanding_localization": out_loc_n,
                "retained_images": total,
                "pending_reviews": pending_rev_n,
            },
            "sources": sorted({r["source"] for r in rows}),
            "segments": sorted({r.get("segment", "") for r in rows if r.get("segment")}),
            "cities": sorted({r.get("city_state", "") for r in rows if r.get("city_state")}),
            "source_stats": source_stats,
        }

    @staticmethod
    def _validate_image_id(image_id: str) -> str:
        clean = str(image_id or "").strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
            raise ValueError("Invalid image identifier.")
        return clean

    def get_item_detail(self, image_id: str, *, include_test_readonly: bool = False) -> dict[str, Any]:
        image_id = self._validate_image_id(image_id)
        rows = self.list_items()
        row = next((r for r in rows if r["image_id"] == image_id), None)
        if not row:
            raise KeyError(f"Unknown image_id: {image_id}")
        if row["split"] == "test" and not include_test_readonly:
            raise ProtectedSplitError("Protected held-out test frame cannot be edited in training annotation mode.")

        src_dir = Path(row["_src_dir"])
        meta_json = src_dir / "metadata" / f"{image_id}.json"
        if meta_json.is_file():
            doc = json.loads(meta_json.read_text(encoding="utf-8"))
        else:
            doc = ann_io._empty(image_id)
            doc["review_status"] = row["review_status"]
            lbl_txt = src_dir / "labels" / f"{image_id}.txt"
            if lbl_txt.is_file() and row["image_available"]:
                img_p = self.project_root / row["filepath"]
                with Image.open(img_p) as im:
                    iw, ih = im.size
                doc["image_width"] = iw
                doc["image_height"] = ih
                for ln in lbl_txt.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    _, cx, cy, bw, bh = map(float, ln.split())
                    doc["pothole_boxes"].append({
                        "x": int(round((cx - bw / 2.0) * iw)),
                        "y": int(round((cy - bh / 2.0) * ih)),
                        "w": max(1, int(round(bw * iw))),
                        "h": max(1, int(round(bh * ih))),
                    })

        doc.setdefault("pothole_boxes", [])
        doc.setdefault("negative_regions", [])
        doc.setdefault("_revision", 1)
        doc.setdefault("unsuitable", False)

        # Ensure dimensions are populated if image exists on disk
        img_p = (self.project_root / row["filepath"]) if row["filepath"] else None
        if img_p and img_p.is_file() and (not doc.get("image_width") or not doc.get("image_height")):
            with Image.open(img_p) as im:
                doc["image_width"], doc["image_height"] = im.size

        _, _, assisted = self._load_manifests()
        ap = assisted.get(image_id, {})
        ai_drafts = ap.get("boxes", [])
        if not ai_drafts and doc.get("draft_ai_boxes"):
            ai_drafts = doc.get("draft_ai_boxes", [])
        if doc.get("draft_ai_boxes") and len(doc.get("draft_ai_boxes", [])) != len(ai_drafts):
            # Prefer canonical doc draft_ai_boxes when present (e.g., after visual audit refinement)
            ai_drafts = doc.get("draft_ai_boxes", [])

        # Check pending autosaved draft
        draft_path = self.drafts_dir / f"{image_id}.json"
        pending_draft = None
        if draft_path.is_file():
            try:
                pending_draft = json.loads(draft_path.read_text(encoding="utf-8"))
            except Exception:
                pending_draft = None

        redaction = self.db.get_privacy_redaction(image_id)

        # Adjacent frames in the same physical road sequence for multi-frame pothole linking
        adjacent_frames: list[dict[str, Any]] = []
        pvid = row.get("parent_video") or ""
        if pvid:
            seq = [
                r for r in rows
                if r.get("parent_video") == pvid and (include_test_readonly or r["split"] != "test")
            ]
            seq.sort(key=lambda x: int(x.get("timestamp_ms") or 0) if str(x.get("timestamp_ms") or "").isdigit() else 0)
            pos = next((i for i, r in enumerate(seq) if r["image_id"] == image_id), -1)
            if pos >= 0:
                lo = max(0, pos - 3)
                hi = min(len(seq), pos + 4)
                for r in seq[lo:hi]:
                    adjacent_frames.append({
                        "image_id": r["image_id"],
                        "timestamp_ms": r.get("timestamp_ms", ""),
                        "pothole_count": r["pothole_count"],
                        "review_status": r["review_status"],
                        "has_gt_event_id": r["has_gt_event_id"],
                        "is_current": r["image_id"] == image_id,
                    })

        return {
            "meta": row,
            "annotation": doc,
            "boxes": editor_boxes(doc),
            "ai_drafts": ai_drafts,
            "ai_assist_meta": {
                "bucket": ap.get("assist_bucket") or doc.get("triage_bucket", ""),
                "model_used": ap.get("model_used") or doc.get("model_name", ""),
                "max_conf": ap.get("max_conf"),
                "annotation_source": doc.get("annotation_source") or ap.get("annotation_source", ""),
                "requires_manual_localization": bool(doc.get("requires_manual_localization") or ap.get("requires_manual_localization")),
            },
            "pending_draft": pending_draft,
            "redaction": redaction,
            "adjacent_frames": adjacent_frames,
            "read_only": row["split"] == "test",
        }

    def save_draft(self, image_id: str, boxes: list[dict[str, Any]], revision: int, notes: str = "") -> dict[str, Any]:
        detail = self.get_item_detail(image_id)
        if detail["read_only"]:
            raise ProtectedSplitError("Cannot save drafts on protected test data.")
        w = max(1, int(detail["annotation"].get("image_width") or 1))
        h = max(1, int(detail["annotation"].get("image_height") or 1))
        # Validate box payload before persisting draft
        apply_editor_boxes(detail["annotation"], boxes, w, h)
        payload = {
            "image_id": image_id,
            "base_revision": revision,
            "boxes": boxes,
            "notes": notes,
            "saved_at": self.db._now(),
        }
        draft_path = self.drafts_dir / f"{image_id}.json"
        tmp = draft_path.with_suffix(".part")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(draft_path)
        return payload

    def _update_cached_row(self, img_id: str, annotation: dict[str, Any]) -> None:
        if not self._index_cache:
            return
        pos_boxes = annotation.get("pothole_boxes", [])
        neg_boxes = annotation.get("negative_regions", [])
        for row in self._index_cache[1]:
            if row["image_id"] == img_id:
                row["review_status"] = annotation.get("review_status") or row["review_status"]
                row["pothole_count"] = len(pos_boxes)
                row["negative_count"] = len(neg_boxes)
                row["shadows_present"] = bool(annotation.get("shadows_present"))
                row["patches_present"] = bool(annotation.get("patches_present"))
                row["manholes_present"] = bool(annotation.get("manholes_present"))
                row["negative_subcategory"] = annotation.get("negative_subcategory", "")
                row["unsuitable"] = bool(annotation.get("unsuitable"))
                row["ground_truth_verified"] = bool(annotation.get("ground_truth_verified"))
                row["has_gt_event_id"] = any(bool(str(b.get("gt_event_id", "")).strip()) for b in pos_boxes)
                if annotation.get("annotation_source"):
                    row["annotation_source"] = annotation["annotation_source"]
                break

    def save_boxes(
        self,
        image_id: str,
        *,
        boxes: list[dict[str, Any]],
        expected_revision: Optional[int] = None,
        actor_role: str = "municipal_inspector",
    ) -> dict[str, Any]:
        with self._lock:
            detail = self.get_item_detail(image_id)
            if detail["read_only"]:
                raise ProtectedSplitError("Protected held-out test annotations cannot be modified.")
            doc = dict(detail["annotation"])
            current_rev = int(doc.get("_revision", 1))
            if expected_revision is not None and int(expected_revision) != current_rev:
                raise RevisionConflictError(
                    f"Annotation was modified elsewhere (expected revision {expected_revision}, found {current_rev}). Reload before saving."
                )
            w = max(1, int(doc.get("image_width") or 1))
            h = max(1, int(doc.get("image_height") or 1))
            updated = apply_editor_boxes(doc, boxes, w, h)
            # Geometric change invalidates ground-truth verification until explicitly re-confirmed
            updated["ground_truth_verified"] = False
            updated["_revision"] = current_rev + 1
            self._persist_canonical(detail["meta"], updated)
            (self.drafts_dir / f"{image_id}.json").unlink(missing_ok=True)
            self.db.log_audit(actor_role, "annotation_boxes_saved", "annotation_image", image_id, {"revision": updated["_revision"], "box_count": len(boxes)})
            self._update_cached_row(image_id, updated)
            return {"annotation": updated, "boxes": editor_boxes(updated)}

    def save_review(
        self,
        image_id: str,
        *,
        review_status: str,
        notes: str = "",
        shadows_present: bool = False,
        patches_present: bool = False,
        manholes_present: bool = False,
        negative_subcategory: str = "",
        unsuitable: bool = False,
        unsuitable_reason: str = "",
        video_id: str = "",
        timestamp_ms: Optional[int] = None,
        ground_truth_verified: bool = False,
        boxes: Optional[list[dict[str, Any]]] = None,
        expected_revision: Optional[int] = None,
        actor_role: str = "municipal_inspector",
    ) -> dict[str, Any]:
        if review_status not in ("reviewed", "uncertain", "unreviewed"):
            raise ValueError(f"Invalid review_status: {review_status}")
        with self._lock:
            detail = self.get_item_detail(image_id)
            if detail["read_only"]:
                raise ProtectedSplitError("Protected held-out test reviews cannot be modified.")
            doc = dict(detail["annotation"])
            current_rev = int(doc.get("_revision", 1))
            if expected_revision is not None and int(expected_revision) != current_rev:
                raise RevisionConflictError(
                    f"Annotation conflict (expected revision {expected_revision}, found {current_rev})."
                )
            if boxes is not None:
                w = max(1, int(doc.get("image_width") or 1))
                h = max(1, int(doc.get("image_height") or 1))
                doc = apply_editor_boxes(doc, boxes, w, h)

            if ground_truth_verified:
                if review_status != "reviewed" or not video_id.strip() or timestamp_ms is None:
                    raise ValueError("Verified ground truth requires reviewed status, video_id, and timestamp_ms.")
                if any(not str(b.get("gt_event_id", "")).strip() for b in doc.get("pothole_boxes", [])):
                    raise ValueError("Every pothole box must carry a physical pothole ID (gt_event_id) for verified ground truth.")

            if doc.get("annotation_source") == "ai_generated":
                doc["ai_draft_source"] = "ai_generated"
            if review_status == "reviewed":
                doc["annotation_source"] = "human_reviewed"
                doc["requires_human_review"] = False

            doc.update({
                "review_status": review_status,
                "uncertain": review_status == "uncertain" or unsuitable,
                "unsuitable": bool(unsuitable),
                "unsuitable_reason": unsuitable_reason.strip(),
                "shadows_present": bool(shadows_present),
                "patches_present": bool(patches_present),
                "manholes_present": bool(manholes_present),
                "negative_subcategory": negative_subcategory.strip(),
                "notes": notes,
                "video_id": video_id.strip(),
                "ground_truth_verified": bool(ground_truth_verified),
                "_revision": current_rev + 1,
            })
            if timestamp_ms is not None:
                if int(timestamp_ms) < 0:
                    raise ValueError("timestamp_ms must be non-negative.")
                doc["timestamp_ms"] = int(timestamp_ms)

            self._persist_canonical(detail["meta"], doc)
            (self.drafts_dir / f"{image_id}.json").unlink(missing_ok=True)
            self.db.log_audit(actor_role, "annotation_review_saved", "annotation_image", image_id, {"review_status": review_status, "revision": doc["_revision"]})
            self._update_cached_row(image_id, doc)
            return {"annotation": doc, "boxes": editor_boxes(doc)}

    def _persist_canonical(self, row: dict[str, Any], annotation: dict[str, Any]) -> None:
        neg_subs = {str(nr.get("subtype", "")).strip().lower() for nr in annotation.get("negative_regions", [])}
        if "shadow" in neg_subs:
            annotation["shadows_present"] = True
        if "repaired_patch" in neg_subs:
            annotation["patches_present"] = True
        if {"manhole", "manhole_cover"} & neg_subs:
            annotation["manholes_present"] = True

        src_dir = Path(row["_src_dir"])
        # Always persist using canonical CSV `row['image_id']` even when legacy `image_id` differs inside JSON
        img_id = row.get("image_id") or annotation["image_id"]
        meta_json = src_dir / "metadata" / f"{img_id}.json"
        meta_json.parent.mkdir(parents=True, exist_ok=True)
        # Atomic JSON write
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=meta_json.parent, suffix=".part", delete=False) as tf:
            tmp_p = Path(tf.name)
            json.dump(annotation, tf, indent=2, ensure_ascii=False)
        os.replace(tmp_p, meta_json)

        # Single-class detector label export: ONLY genuine pothole boxes become class 0
        iw = max(1, int(annotation.get("image_width") or 1))
        ih = max(1, int(annotation.get("image_height") or 1))
        yolo_lines = []
        for b in annotation.get("pothole_boxes", []):
            cx = (float(b["x"]) + float(b["w"]) / 2.0) / iw
            cy = (float(b["y"]) + float(b["h"]) / 2.0) / ih
            nw = float(b["w"]) / iw
            nh = float(b["h"]) / ih
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if annotation.get("review_status") == "reviewed" and not annotation.get("uncertain"):
            lbl_path = src_dir / "labels" / f"{img_id}.txt"
            lbl_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=lbl_path.parent, suffix=".part", delete=False) as ltf:
                ltmp = Path(ltf.name)
                ltf.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))
            os.replace(ltmp, lbl_path)

        meta_csv = Path(row["_meta_csv"])
        if meta_csv.exists():
            updates = {
                key: str(annotation.get(key, "")).lower() if isinstance(annotation.get(key), bool) else str(annotation.get(key, ""))
                for key in ("review_status", "shadows_present", "patches_present", "manholes_present", "uncertain", "notes", "negative_subcategory")
            }
            updates["pothole_count"] = str(len(annotation.get("pothole_boxes", [])))
            update_inventory(meta_csv, img_id, updates)

    def get_image_path_for_id(self, image_id: str, *, include_test_readonly: bool = True) -> Optional[Path]:
        clean_id = self._validate_image_id(image_id)
        rows = self.list_items()
        row = next((r for r in rows if r["image_id"] == clean_id), None)
        if not row or not row["filepath"]:
            return None
        if row["split"] == "test" and not include_test_readonly:
            raise ProtectedSplitError("Protected held-out test imagery requires read-only research authorization.")
        p = self.project_root / str(row["filepath"]).replace("\\", "/")
        return p if p.is_file() else None

    def get_thumbnail_path(self, image_id: str) -> Optional[Path]:
        src = self.get_image_path_for_id(image_id)
        if not src:
            return None
        thumb = self.thumbs_dir / f"{image_id}.jpg"
        if thumb.is_file() and thumb.stat().st_mtime >= src.stat().st_mtime:
            return thumb
        with Image.open(src) as im:
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((320, 240), Image.Resampling.BILINEAR)
            im_rgb.save(thumb, format="JPEG", quality=82)
        return thumb

    def get_roi_preview_path(self, image_id: str) -> Path:
        rows = self.list_items()
        row = next((r for r in rows if r["image_id"] == image_id), None)
        if not row or not row["filepath"]:
            raise FileNotFoundError(f"Source image unavailable on disk for {image_id}.")
        src_path = self.project_root / row["filepath"]
        detail = self.get_item_detail(image_id, include_test_readonly=True)
        ann = detail["annotation"]
        iw = max(1, int(ann.get("image_width") or 1))
        ih = max(1, int(ann.get("image_height") or 1))
        norm_boxes = [
            (0, (float(b["x"]) + float(b["w"]) / 2.0) / iw, (float(b["y"]) + float(b["h"]) / 2.0) / ih,
             float(b["w"]) / iw, float(b["h"]) / ih)
            for b in ann.get("pothole_boxes", [])
        ]
        roi = DEFAULT_SOURCE_ROIS.get(row["source"], DEFAULT_SOURCE_ROIS["rdd2022_usa"])
        with Image.open(src_path) as im:
            res = apply_roi_crop(im.convert("RGB"), norm_boxes, roi)
        prev = res.image.copy()
        cw, ch = prev.size
        draw = ImageDraw.Draw(prev)
        for _, cx, cy, bw, bh in res.boxes:
            draw.rectangle(
                ((cx - bw / 2.0) * cw, (cy - bh / 2.0) * ch, (cx + bw / 2.0) * cw, (cy + bh / 2.0) * ch),
                outline="#22c55e",
                width=max(2, cw // 300),
            )
        out_p = self.roi_preview_dir / f"{image_id}_roi.jpg"
        prev.save(out_p, format="JPEG", quality=88)
        return out_p

    def run_on_demand_ai_suggest(self, image_id: str, model_path: Path) -> dict[str, Any]:
        detail = self.get_item_detail(image_id)
        if detail["read_only"]:
            raise ProtectedSplitError("Cannot generate AI training suggestions on protected test frames.")
        src_path = self.get_image_path_for_id(image_id)
        if not src_path:
            raise FileNotFoundError(f"Image file unavailable on disk for {image_id}.")
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Detector weights file '{model_path.name}' is not present locally. "
                "Existing offline proposals (if cached) remain available."
            )
        from ultralytics import YOLO
        from src.detector.inference import predict_frame_detections
        from src.utils.config import resolve_device

        bgr = cv2.imread(str(src_path))
        if bgr is None:
            raise ValueError(f"Unable to decode image: {src_path}")
        meta = load_checkpoint_metadata(model_path)
        src_name = detail["meta"]["source"]
        profile = str(meta.get("preprocessing_profile", "full_frame"))
        tile_wide = bool(meta.get("tile_wide_roi", False) or profile == "roi_tiled")
        roi = DEFAULT_SOURCE_ROIS.get(src_name) if profile in {"roi", "roi_tiled"} else None

        model = YOLO(str(model_path))
        preds = predict_frame_detections(
            model,
            bgr,
            conf=0.20,
            iou=0.50,
            imgsz=int(meta.get("input_imgsz", 960)),
            device=resolve_device("auto"),
            roi=roi,
            tile_wide_roi=tile_wide,
            target_class_id=0,
        )
        drafts = [
            {
                "id": f"ai_{image_id}_{i}",
                "category": "pothole",
                "x": int(round(p["x1"])),
                "y": int(round(p["y1"])),
                "w": max(1, int(round(p["x2"] - p["x1"]))),
                "h": max(1, int(round(p["y2"] - p["y1"]))),
                "confidence": round(float(p["conf"]), 4),
                "model_used": model_path.name,
            }
            for i, p in enumerate(preds)
        ]
        # Store separately from verified pothole_boxes
        doc = dict(detail["annotation"])
        doc["draft_ai_boxes"] = drafts
        self._persist_canonical(detail["meta"], doc)
        return {"drafts": drafts, "model_used": model_path.name}

    def save_redaction(
        self,
        *,
        target_id: str,
        target_type: str,
        source_path: Path,
        masks: list[dict[str, Any]],
        actor_role: str = "municipal_inspector",
    ) -> dict[str, Any]:
        """Persist reversible redaction masks and render a separate privacy-safe derivative without touching raw files."""
        if not source_path.is_file():
            raise FileNotFoundError(f"Source image not found: {source_path}")
        with Image.open(source_path) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            out = im_rgb.copy()
        out.info.clear()
        draw = ImageDraw.Draw(out)
        clean_masks = []
        for idx, m in enumerate(masks):
            x = max(0, min(w - 1, int(round(float(m["x"])))))
            y = max(0, min(h - 1, int(round(float(m["y"])))))
            mw = max(1, min(w - x, int(round(float(m["w"])))))
            mh = max(1, min(h - y, int(round(float(m["h"])))))
            draw.rectangle((x, y, x + mw - 1, y + mh - 1), fill="#0F172A")
            clean_masks.append({
                "id": str(m.get("id") or f"mask_{idx}"),
                "x": x,
                "y": y,
                "w": mw,
                "h": mh,
                "kind": str(m.get("kind") or "plate"),
                "source": str(m.get("source") or "manual"),
            })

        red_path = self.redacted_dir / f"{target_id}.jpg"
        with tempfile.NamedTemporaryFile(dir=self.redacted_dir, suffix=".part", delete=False) as tf:
            tmp_p = Path(tf.name)
            out.save(tf, format="JPEG", quality=92)
        os.replace(tmp_p, red_path)

        try:
            src_rel = source_path.resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            src_rel = str(source_path)
        try:
            red_rel = red_path.resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            red_rel = str(red_path)

        saved = self.db.save_privacy_redaction(
            target_id=target_id,
            target_type=target_type,
            source_filepath=src_rel,
            redacted_filepath=red_rel,
            masks=clean_masks,
            auto_detected_count=sum(1 for m in clean_masks if m["source"] == "auto_suggestion"),
            reviewed=True,
        )
        if target_type == "contribution":
            self.db.update_contribution(target_id, redacted_filepath=red_rel)
        self.db.log_audit(actor_role, "privacy_redaction_saved", target_type, target_id, {"mask_count": len(clean_masks)})
        return saved

    def detect_plate_candidates(self, source_path: Path) -> list[dict[str, Any]]:
        """Propose draft license-plate privacy mask regions using OpenCV cascade when available.

        All returned boxes are marked source='auto_suggestion' and require human verification.
        """
        if not source_path.is_file():
            return []
        bgr = cv2.imread(str(source_path))
        if bgr is None:
            return []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        suggestions: list[dict[str, Any]] = []
        cascade_file = Path(cv2.data.haarcascades) / "haarcascade_russian_plate_number.xml"
        if cascade_file.is_file():
            clf = cv2.CascadeClassifier(str(cascade_file))
            plates = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 14))
            for idx, (x, y, w, h) in enumerate(plates):
                suggestions.append({
                    "id": f"auto_plate_{idx}",
                    "x": int(x),
                    "y": int(y),
                    "w": int(w),
                    "h": int(h),
                    "kind": "plate",
                    "source": "auto_suggestion",
                })
        return suggestions

    def list_video_annotation_sources(self) -> list[dict[str, Any]]:
        """List local videos paired with their extracted annotation frame counts."""
        items = self.list_items()
        frames_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in items:
            if r["parent_video"]:
                frames_by_vid[r["parent_video"]].append(r)

        videos: list[dict[str, Any]] = []
        local_vid_dir = self.project_root / "data" / "raw" / "local_video"
        disk_videos = sorted(
            p for p in local_vid_dir.glob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi"}
        ) if local_vid_dir.is_dir() else []

        # Map extracted video_frames / smartphone recordings
        for vpath in disk_videos:
            stem = vpath.stem
            matched_key = "local_smartphone_video_0001" if "Green Bay Road 5 min" in stem else stem.replace(" ", "_")
            frames = sorted(
                frames_by_vid.get(matched_key, []),
                key=lambda x: int(x.get("timestamp_ms") or 0) if str(x.get("timestamp_ms") or "").isdigit() else 0,
            )
            videos.append({
                "video_key": matched_key,
                "filename": vpath.name,
                "filepath": vpath.relative_to(self.project_root).as_posix(),
                "frame_count": len(frames),
                "reviewed_frames": sum(1 for f in frames if f["review_status"] == "reviewed"),
                "verified_gt_frames": sum(1 for f in frames if f["ground_truth_verified"]),
                "has_video_file": True,
            })

        # Also include dashcam video groups from annotations even if raw mp4 resides on lab machine
        seen_keys = {v["video_key"] for v in videos}
        for vkey, flist in sorted(frames_by_vid.items()):
            if vkey in seen_keys:
                continue
            videos.append({
                "video_key": vkey,
                "filename": vkey,
                "filepath": "",
                "frame_count": len(flist),
                "reviewed_frames": sum(1 for f in flist if f["review_status"] == "reviewed"),
                "verified_gt_frames": sum(1 for f in flist if f["ground_truth_verified"]),
                "has_video_file": False,
            })
        return videos

    def get_video_frames(self, video_key: str) -> dict[str, Any]:
        items = [r for r in self.list_items() if r["parent_video"] == video_key]
        items.sort(key=lambda x: int(x.get("timestamp_ms") or 0) if str(x.get("timestamp_ms") or "").isdigit() else 0)
        # Collect unique physical pothole IDs linked across frames
        physical_ids: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in items:
            src_dir = Path(r["_src_dir"])
            mj = src_dir / "metadata" / f"{r['image_id']}.json"
            if mj.is_file():
                try:
                    doc = json.loads(mj.read_text(encoding="utf-8"))
                    for b in doc.get("pothole_boxes", []):
                        gid = str(b.get("gt_event_id") or "").strip()
                        if gid:
                            physical_ids[gid].append({
                                "image_id": r["image_id"],
                                "timestamp_ms": r["timestamp_ms"],
                            })
                except Exception:
                    pass
        return {
            "video_key": video_key,
            "frames": items,
            "physical_potholes": [
                {"gt_event_id": gid, "sightings": len(refs), "frames": refs}
                for gid, refs in sorted(physical_ids.items())
            ],
        }
