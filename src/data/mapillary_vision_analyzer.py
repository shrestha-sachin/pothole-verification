"""Tiled VLM analysis, MacBook CV screening, ruled visual-audit sheets, and canonical draft writer for Mapillary segment_004."""
from __future__ import annotations

import base64
import csv
import datetime as dt
import io
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

from src.data.mapillary_collector import load_env_token
from src.utils.config import ANNOTATED_DIR, MANIFESTS_DIR, PROJECT_ROOT, RAW_DIR, REPORTS_DIR, RESULTS_DIR

VLM_MODEL_NAME = "grok-4.20-0309-non-reasoning"
VISUAL_AUDIT_MODEL = "gemini-4-hydrogen-visual-review"
MODEL_VERSION = "vlm-tiled-roi-v1"

CATEGORY_ALIASES = {
    "pothole": "pothole",
    "shadow": "shadow",
    "repaired_patch": "repaired_patch",
    "patch": "repaired_patch",
    "manhole": "manhole",
    "manhole_cover": "manhole",
    "utility_cover": "manhole",
    "crack": "crack",
    "road_crack": "crack",
    "road_marking": "road_marking",
    "marking": "road_marking",
    "water_reflection": "water_reflection",
    "water": "water_reflection",
    "reflection": "water_reflection",
    "glare": "water_reflection",
    "other_confusing": "other_confusing",
    "other": "other_confusing",
}

PREVIEW_COLORS = {
    "pothole": "#EF4444",
    "shadow": "#A855F7",
    "repaired_patch": "#3B82F6",
    "manhole": "#10B981",
    "crack": "#F97316",
    "road_marking": "#14B8A6",
    "water_reflection": "#0EA5E9",
    "other_confusing": "#D946EF",
}


def _nms_boxes(boxes: list[dict[str, Any]], iou_thresh: float = 0.45) -> list[dict[str, Any]]:
    """Deduplicate overlapping boxes within the same category across overlapping ROI tiles."""
    if len(boxes) <= 1:
        return boxes
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for b in boxes:
        by_cat.setdefault(b["category"], []).append(b)
    kept: list[dict[str, Any]] = []
    for cat, items in by_cat.items():
        # Sort largest area or localizable first
        items_sorted = sorted(items, key=lambda x: (1 if x.get("localizable", True) else 0, x["w"] * x["h"]), reverse=True)
        cat_kept: list[dict[str, Any]] = []
        for cand in items_sorted:
            cx1, cy1, cx2, cy2 = cand["x"], cand["y"], cand["x"] + cand["w"], cand["y"] + cand["h"]
            ca = max(1, cand["w"] * cand["h"])
            dup = False
            for k in cat_kept:
                kx1, ky1, kx2, ky2 = k["x"], k["y"], k["x"] + k["w"], k["y"] + k["h"]
                ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
                ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0:
                    ka = max(1, k["w"] * k["h"])
                    iou = inter / float(ca + ka - inter)
                    if iou >= iou_thresh or (inter / float(min(ca, ka)) >= 0.78):
                        dup = True
                        break
            if not dup:
                cat_kept.append(cand)
        kept.extend(cat_kept)
    return kept


def _encode_tile_b64(tile_img: Image.Image, max_side: int = 1280, quality: int = 88) -> str:
    tw, th = tile_img.size
    if max(tw, th) > max_side:
        scale = max_side / float(max(tw, th))
        tile_img = tile_img.resize((max(1, int(round(tw * scale))), max(1, int(round(th * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    tile_img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_single_image_vlm(
    *,
    image_id: str,
    image_path: Path,
    api_key: str,
    cache_dir: Path,
    thumb_dir: Path,
    model_name: str = VLM_MODEL_NAME,
    force: bool = False,
) -> dict[str, Any]:
    """Run 2-tile Road ROI Grok Vision analysis + thumbnail caching for one image (resumable)."""
    cache_file = cache_dir / f"{image_id}.json"
    if cache_file.is_file() and not force:
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    with Image.open(image_path) as raw_im:
        im = raw_im.convert("RGB")
        iw, ih = im.size
        # Cache thumbnail atomically for Annotation Studio queue
        thumb_p = thumb_dir / f"mapillary_{image_id}.jpg"
        if not thumb_p.is_file():
            th_im = im.copy()
            th_im.thumbnail((320, 240), Image.Resampling.BILINEAR)
            tmp_th = thumb_p.with_suffix(".jpg.part")
            th_im.save(tmp_th, format="JPEG", quality=82)
            tmp_th.replace(thumb_p)

        # Two overlapping horizontal road-surface ROI tiles (y = 44%..99% of frame)
        y0 = int(round(ih * 0.44))
        y1 = int(round(ih * 0.995))
        tiles = [
            (0, y0, int(round(iw * 0.58)), y1),
            (int(round(iw * 0.42)), y0, iw, y1),
        ]

        tile_results = []
        raw_boxes: list[dict[str, Any]] = []
        total_cost_usd = 0.0

        for tidx, (tx1, ty1, tx2, ty2) in enumerate(tiles):
            crop = im.crop((tx1, ty1, tx2, ty2))
            cw, ch = crop.size
            b64 = _encode_tile_b64(crop, max_side=1280, quality=88)

            prompt = (
                f"Analyze this cropped US forward-facing road pavement tile (original tile size {cw}x{ch} px).\n"
                "Evaluate road visibility, pavement moisture (dry vs wet), daylight/image quality, and locate ONLY features ON THE ROAD PAVEMENT SURFACE (never on cars, houses, lawns, sky, or sidewalks):\n"
                "- \"pothole\": genuine open asphalt/concrete cavities or spalled holes with broken pavement edges.\n"
                "  Do NOT classify smooth dark shadows, tar seal seams, flat dark asphalt patches, or painted markings as potholes.\n"
                "- \"repaired_patch\": dark or mismatched utility cuts, filled cold-mix patches, or sealed rectangular/irregular asphalt repairs on the road surface.\n"
                "- Other hard negatives on pavement: \"shadow\" (cast tree/pole/vehicle shadows ON the asphalt), \"manhole\", \"crack\", \"road_marking\", \"water_reflection\", \"other_confusing\".\n\n"
                "Coordinates MUST use an integer 0 to 1000 scale relative to THIS cropped tile "
                "(0 = top/left edge of tile, 1000 = bottom/right edge of tile). Example: [420, 680, 560, 770].\n"
                "If you suspect a pothole is present but cannot tightly localize its box, set has_potential_pothole=true and localizable=false.\n"
                "Return strict JSON only:\n"
                "{\n"
                "  \"road_visible\": true,\n"
                "  \"pavement_condition\": \"dry|wet|snow_slush|unclear\",\n"
                "  \"lighting\": \"clear_daylight|overcast_daylight|dusk_dark|glare_washed\",\n"
                "  \"perspective\": \"forward_vehicle|side_or_angled|obstructed\",\n"
                "  \"quality_sufficient\": true,\n"
                "  \"quality_issues\": [],\n"
                "  \"has_potential_pothole\": false,\n"
                "  \"uncertain_road_defect\": false,\n"
                "  \"detections\": [\n"
                "    {\"category\": \"pothole\", \"bbox_xyxy_norm_1000\": [x1, y1, x2, y2], \"localizable\": true, \"note\": \"...\"}\n"
                "  ]\n"
                "}"
            )

            resp = requests.post(
                "https://api.x.ai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model_name,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                },
                timeout=60,
            )
            if not resp.ok:
                raise RuntimeError(f"xAI API HTTP {resp.status_code}: {resp.text[:250]}")
            payload = resp.json()
            total_cost_usd += float((payload.get("usage") or {}).get("cost_in_usd_ticks", 0)) / 1e10
            parsed = json.loads(payload["choices"][0]["message"]["content"])
            tile_results.append({
                "tile_idx": tidx,
                "tile_rect": [tx1, ty1, tx2, ty2],
                "road_visible": bool(parsed.get("road_visible", True)),
                "pavement_condition": str(parsed.get("pavement_condition", "dry")),
                "lighting": str(parsed.get("lighting", "clear_daylight")),
                "perspective": str(parsed.get("perspective", "forward_vehicle")),
                "quality_sufficient": bool(parsed.get("quality_sufficient", True)),
                "quality_issues": [str(q) for q in (parsed.get("quality_issues") or [])],
                "has_potential_pothole": bool(parsed.get("has_potential_pothole", False)),
                "uncertain_road_defect": bool(parsed.get("uncertain_road_defect", False)),
            })

            for det in parsed.get("detections") or []:
                cat_raw = str(det.get("category") or "").strip().lower()
                cat = CATEGORY_ALIASES.get(cat_raw)
                coords = det.get("bbox_xyxy_norm_1000")
                if not cat or not isinstance(coords, list) or len(coords) != 4:
                    continue
                try:
                    x1n, y1n, x2n, y2n = [float(v) for v in coords]
                except (TypeError, ValueError):
                    continue
                if x2n < x1n:
                    x1n, x2n = x2n, x1n
                if y2n < y1n:
                    y1n, y2n = y2n, y1n

                bx1 = max(0, min(iw - 1, int(round((x1n / 1000.0) * cw)) + tx1))
                by1 = max(0, min(ih - 1, int(round((y1n / 1000.0) * ch)) + ty1))
                bx2 = max(bx1 + 1, min(iw, int(round((x2n / 1000.0) * cw)) + tx1))
                by2 = max(by1 + 1, min(ih, int(round((y2n / 1000.0) * ch)) + ty1))
                bw, bh = bx2 - bx1, by2 - by1
                if bw < 10 or bh < 10:
                    continue
                if bw > iw * 0.85 and bh > ih * 0.75:
                    continue
                raw_boxes.append({
                    "category": cat,
                    "x": bx1,
                    "y": by1,
                    "w": bw,
                    "h": bh,
                    "localizable": bool(det.get("localizable", True)),
                    "note": str(det.get("note") or "")[:200],
                    "tile_idx": tidx,
                })

    merged = _nms_boxes(raw_boxes, iou_thresh=0.45)
    for b_idx, b in enumerate(merged):
        b["id"] = f"ai_mly_{image_id}_{b_idx}"
        b["annotation_source"] = "ai_generated"
        b["model_name"] = model_name
        b["model_version"] = MODEL_VERSION
        b["confidence"] = None  # Never fabricate numerical confidence for VLM output

    road_visible = any(t["road_visible"] for t in tile_results)
    pavement_wet = any(t["pavement_condition"] in {"wet", "snow_slush"} for t in tile_results)
    pavement_conds = [t["pavement_condition"] for t in tile_results]
    lightings = [t["lighting"] for t in tile_results]
    perspectives = [t["perspective"] for t in tile_results]
    quality_ok = all(t["quality_sufficient"] for t in tile_results)
    q_issues = sorted({q for t in tile_results for q in t["quality_issues"] if q})
    has_pot = any(t["has_potential_pothole"] for t in tile_results) or any(b["category"] == "pothole" for b in merged)
    uncertain_flag = any(t["uncertain_road_defect"] for t in tile_results)

    out = {
        "image_id": image_id,
        "image_width": iw,
        "image_height": ih,
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "analyzed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "api_cost_usd": round(total_cost_usd, 6),
        "road_visible": road_visible,
        "pavement_wet": pavement_wet,
        "pavement_condition": "wet" if "wet" in pavement_conds else ("snow_slush" if "snow_slush" in pavement_conds else pavement_conds[0]),
        "lighting": lightings[0] if lightings else "clear_daylight",
        "perspective": perspectives[0] if perspectives else "forward_vehicle",
        "quality_sufficient": quality_ok,
        "quality_issues": q_issues,
        "has_potential_pothole": has_pot,
        "uncertain_road_defect": uncertain_flag,
        "detections": merged,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".json.part")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(cache_file)
    return out


def run_batch_vlm_analysis(
    *,
    segment_dir: Path,
    limit: Optional[int] = None,
    max_workers: int = 6,
    force: bool = False,
) -> dict[str, Any]:
    """Run resumable tiled Grok Vision analysis on all images in segment_dir/manifest.csv."""
    api_key = load_env_token("XAI_API_KEY")
    manifest_p = segment_dir / "manifest.csv"
    with manifest_p.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if limit is not None:
        rows = rows[:limit]

    cache_dir = RESULTS_DIR / "cache" / f"{segment_dir.name}_vlm"
    thumb_dir = RESULTS_DIR / "cache" / "thumbs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    lock = threading.Lock()
    t0 = time.time()

    def _work(row: dict[str, str]) -> None:
        iid = row["image_id"]
        img_p = segment_dir / row["filename"]
        try:
            res = analyze_single_image_vlm(
                image_id=iid,
                image_path=img_p,
                api_key=api_key,
                cache_dir=cache_dir,
                thumb_dir=thumb_dir,
                force=force,
            )
            with lock:
                results[iid] = res
                done = len(results)
                if done % 25 == 0 or done == len(rows):
                    cost = sum(r.get("api_cost_usd", 0.0) for r in results.values())
                    pot = sum(1 for r in results.values() if r.get("has_potential_pothole"))
                    print(
                        f"[VLM] {done}/{len(rows)} analyzed ({time.time()-t0:.1f}s, "
                        f"potential_pothole_imgs={pot}, cost=${cost:.2f})",
                        flush=True,
                    )
        except Exception as exc:
            with lock:
                errors.append(f"{iid}: {type(exc).__name__}: {exc}")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_work, r) for r in rows]
        for f in as_completed(futs):
            f.result()

    return {
        "total_requested": len(rows),
        "analyzed_count": len(results),
        "error_count": len(errors),
        "errors": errors[:20],
        "potential_pothole_images": sum(1 for r in results.values() if r.get("has_potential_pothole")),
        "total_api_cost_usd": round(sum(r.get("api_cost_usd", 0.0) for r in results.values()), 4),
    }


def build_ruled_contact_sheets(
    *,
    segment_dir: Path,
    image_ids: list[str],
    out_dir: Path,
    roi_y_frac: float = 0.48,
    cell_width: int = 1024,
    draw_existing_vlm: bool = True,
) -> list[dict[str, Any]]:
    """Build 2x2 ruled road-ROI contact sheets for fast direct visual review and tight box verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vlm_dir = RESULTS_DIR / "cache" / f"{segment_dir.name}_vlm"
    sheets_meta: list[dict[str, Any]] = []
    pad = 24

    for s_idx in range(0, len(image_ids), 4):
        batch = image_ids[s_idx : s_idx + 4]
        cells: list[Image.Image] = []
        cell_records: list[dict[str, Any]] = []
        max_h = 0

        for c_idx, iid in enumerate(batch):
            img_p = segment_dir / "images" / f"{iid}.jpg"
            with Image.open(img_p) as raw_im:
                im = raw_im.convert("RGB")
                iw, ih = im.size
                y0 = int(round(ih * roi_y_frac))
                roi = im.crop((0, y0, iw, ih))
                rh = max(1, int(round((ih - y0) * cell_width / float(iw))))
                roi_rs = roi.resize((cell_width, rh), Image.Resampling.LANCZOS)

            # Overlay subtle VLM detections if requested so visual audit sees any drift/misses
            vlm_p = vlm_dir / f"{iid}.json"
            vlm_doc = json.loads(vlm_p.read_text(encoding="utf-8")) if vlm_p.is_file() else {}
            if draw_existing_vlm and vlm_doc.get("detections"):
                dr_r = ImageDraw.Draw(roi_rs)
                sx = cell_width / float(iw)
                sy = rh / float(max(1, ih - y0))
                for d in vlm_doc["detections"]:
                    if d["category"] not in ("pothole", "manhole", "repaired_patch", "shadow"):
                        continue
                    bx1 = d["x"] * sx
                    by1 = (d["y"] - y0) * sy
                    bx2 = (d["x"] + d["w"]) * sx
                    by2 = (d["y"] + d["h"] - y0) * sy
                    col = PREVIEW_COLORS.get(d["category"], "#F59E0B")
                    dr_r.rectangle([bx1, by1, bx2, by2], outline=col, width=2)

            cell = Image.new("RGB", (cell_width + 2 * pad, rh + 2 * pad), (15, 23, 42))
            cell.paste(roi_rs, (pad, pad))
            dr = ImageDraw.Draw(cell)
            pot_flag = "POT?" if vlm_doc.get("has_potential_pothole") else "clean"
            dr.text((pad, 4), f"[{c_idx}] {iid} ({iw}x{ih}, ROI y={y0}..{ih}) [{pot_flag}]", fill=(250, 204, 21))
            for t in range(0, 1001, 100):
                tx = pad + int(round(t / 1000.0 * cell_width))
                ty = pad + int(round(t / 1000.0 * rh))
                dr.line([(tx, pad - 5), (tx, pad)], fill=(148, 163, 184))
                dr.line([(tx, pad + rh), (tx, pad + rh + 5)], fill=(148, 163, 184))
                dr.line([(pad - 5, ty), (pad, ty)], fill=(148, 163, 184))
                if t < 1000 and t % 200 == 0:
                    dr.text((tx + 2, pad + rh + 4), str(t), fill=(226, 232, 240))
                    dr.text((2, ty + 2), str(t), fill=(226, 232, 240))
            cells.append(cell)
            max_h = max(max_h, cell.size[1])
            cell_records.append({
                "cell_idx": c_idx,
                "image_id": iid,
                "orig_width": iw,
                "orig_height": ih,
                "roi_y0": y0,
                "roi_y1": ih,
            })

        cw = cell_width + 2 * pad
        grid = Image.new("RGB", (cw * 2, max_h * 2), (10, 15, 28))
        for i, c in enumerate(cells):
            grid.paste(c, ((i % 2) * cw, (i // 2) * max_h))
        sheet_name = f"sheet_{s_idx // 4:04d}.jpg"
        sheet_p = out_dir / sheet_name
        grid.save(sheet_p, format="JPEG", quality=88)
        sheets_meta.append({"sheet": str(sheet_p), "cells": cell_records})

    idx_p = out_dir / "sheets_index.json"
    idx_p.write_text(json.dumps(sheets_meta, indent=2), encoding="utf-8")
    return sheets_meta


def _classify_triage_bucket(
    *,
    vlm: dict[str, Any],
    scr: dict[str, Any],
    audit: Optional[dict[str, Any]],
    drafts: list[dict[str, Any]],
    quality_flags: list[str],
    requires_manual_loc: bool,
) -> str:
    """Assign each image to one of the 10 priority review buckets."""
    # Check quality issues first if image has severe visual issues / unusable road
    severe_q = {"blurry_road", "excessively_dark", "severe_glare_overexposed", "possible_snow_glare", "insufficient_road_visibility"}
    if not vlm.get("road_visible", True) or not vlm.get("quality_sufficient", True) or (set(quality_flags) & severe_q) or vlm.get("pavement_wet"):
        if not any(d["category"] == "pothole" for d in drafts):
            return "quality_issue"

    if audit and audit.get("model_disagreement"):
        return "model_disagreement"

    is_verified_no_pot = bool(audit and audit.get("verified_no_pothole"))
    pothole_drafts = [d for d in drafts if d["category"] == "pothole"]
    if pothole_drafts and not is_verified_no_pot:
        has_tight_loc = any(d.get("localizable", True) for d in pothole_drafts)
        if (audit and audit.get("requires_manual_localization")) or not has_tight_loc:
            return "potential_pothole_needs_localization"
        return "strong_pothole_candidate"

    if not is_verified_no_pot and (requires_manual_loc or vlm.get("has_potential_pothole")):
        return "potential_pothole_needs_localization"

    if vlm.get("uncertain_road_defect"):
        return "uncertain_detection"

    # Disagreement check: strong local CV pavement distress with 0 VLM pothole/patch/manhole explanations
    cats = {d["category"] for d in drafts}
    if float(scr.get("pavement_distress_score") or 0.0) >= 34.0 and not (cats & {"pothole", "repaired_patch", "manhole", "shadow"}):
        return "model_disagreement"

    if "repaired_patch" in cats:
        return "repaired_patch_candidate"
    if "manhole" in cats:
        return "manhole_candidate"
    if "shadow" in cats:
        return "shadow_candidate"
    if cats & {"crack", "road_marking", "water_reflection", "other_confusing"}:
        return "other_hard_negative"
    if quality_flags:
        return "quality_issue"
    return "no_detected_potholes"


def materialize_segment_annotations(
    *,
    segment_dir: Path,
    visual_audit_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Combine manifest, CV screening, VLM results, and direct visual audit into canonical unreviewed draft annotations."""
    manifest_p = segment_dir / "manifest.csv"
    screen_p = segment_dir / "screening_metrics.json"
    vlm_dir = RESULTS_DIR / "cache" / f"{segment_dir.name}_vlm"

    with manifest_p.open(encoding="utf-8", newline="") as fh:
        manifest_rows = list(csv.DictReader(fh))
    screening = json.loads(screen_p.read_text(encoding="utf-8")) if screen_p.is_file() else {}
    visual_audit: dict[str, Any] = {}
    if visual_audit_path and visual_audit_path.is_file():
        visual_audit = json.loads(visual_audit_path.read_text(encoding="utf-8"))

    map_meta_dir = ANNOTATED_DIR / "mapillary" / "metadata"
    map_meta_dir.mkdir(parents=True, exist_ok=True)
    ann_csv_path = map_meta_dir / "annotations.csv"

    # Load existing annotations.csv preserving all existing rows untouched!
    existing_csv_rows: dict[str, dict[str, str]] = {}
    csv_fields = [
        "image_id", "legacy_image_id", "sequence_id", "split", "group_id",
        "review_status", "pothole_count", "shadows_present", "patches_present",
        "manholes_present", "negative_subcategory",
    ]
    if ann_csv_path.is_file():
        with ann_csv_path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames:
                csv_fields = list(reader.fieldnames)
            for r in reader:
                if r.get("image_id"):
                    existing_csv_rows[r["image_id"]] = r

    proposals_seg4: dict[str, Any] = {}
    bucket_counts: Counter[str] = Counter()
    box_counts_by_cat: Counter[str] = Counter()
    city_counts: Counter[str] = Counter()
    seq_counts: Counter[str] = Counter()
    summary_stats: Counter[str] = Counter()

    for mrow in manifest_rows:
        iid = mrow["image_id"]
        canon_id = f"mapillary_{iid}"
        scr = screening.get(iid, {})
        vlm_file = vlm_dir / f"{iid}.json"
        vlm = json.loads(vlm_file.read_text(encoding="utf-8")) if vlm_file.is_file() else {}
        audit = visual_audit.get(iid)

        iw = int(mrow.get("width") or vlm.get("image_width") or scr.get("actual_width") or 2048)
        ih = int(mrow.get("height") or vlm.get("image_height") or scr.get("actual_height") or 1536)

        # Build draft boxes: if direct visual audit supplied refined boxes, use those (tightly verified!);
        # otherwise use VLM tiled detections.
        if audit and isinstance(audit.get("boxes"), list):
            drafts = []
            for idx, b in enumerate(audit["boxes"]):
                x = max(0, min(iw - 1, int(round(b["x"]))))
                y = max(0, min(ih - 1, int(round(b["y"]))))
                w = max(1, min(iw - x, int(round(b["w"]))))
                h = max(1, min(ih - y, int(round(b["h"]))))
                cat = CATEGORY_ALIASES.get(str(b.get("category", "")).lower(), str(b.get("category", "other_confusing")))
                drafts.append({
                    "id": b.get("id") or f"ai_{canon_id}_{idx}",
                    "category": cat,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "annotation_source": "ai_generated",
                    "model_name": f"{VLM_MODEL_NAME} + {VISUAL_AUDIT_MODEL}",
                    "model_version": MODEL_VERSION,
                    "confidence": None,
                    "localizable": bool(b.get("localizable", True)),
                    "verified_by_visual_audit": True,
                    "note": str(b.get("note") or ""),
                })
            model_used = f"{VLM_MODEL_NAME} + {VISUAL_AUDIT_MODEL}"
        else:
            raw_clean = []
            for d in vlm.get("detections") or []:
                x = max(0, min(iw - 1, int(round(d["x"]))))
                y = max(0, min(ih - 1, int(round(d["y"]))))
                w = max(1, min(iw - x, int(round(d["w"]))))
                h = max(1, min(ih - y, int(round(d["h"]))))
                cat = d["category"]
                # Drop degenerate repetitive thin strips or >55% image-area background boxes from raw VLM output
                if (w * h) > 0.50 * iw * ih:
                    continue
                if cat not in ("road_marking", "crack") and (w / max(1, h) > 12.0 or h / max(1, w) > 12.0):
                    continue
                raw_clean.append({**d, "x": x, "y": y, "w": w, "h": h, "category": cat})
            # Strict NMS + per-category cap to avoid repetitive hallucination loops (e.g., 30 stacked stripes)
            raw_clean = _nms_boxes(raw_clean, iou_thresh=0.35)
            cat_caps = {"pothole": 6, "repaired_patch": 5, "manhole": 5, "shadow": 5, "crack": 5, "road_marking": 6, "water_reflection": 4, "other_confusing": 4}
            cat_seen: Counter[str] = Counter()
            drafts = []
            for d in raw_clean:
                cat = d["category"]
                if cat_seen[cat] >= cat_caps.get(cat, 5):
                    continue
                cat_seen[cat] += 1
                drafts.append({
                    "id": d.get("id") or f"ai_{canon_id}_{len(drafts)}",
                    "category": cat,
                    "x": d["x"],
                    "y": d["y"],
                    "w": d["w"],
                    "h": d["h"],
                    "annotation_source": "ai_generated",
                    "model_name": VLM_MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "confidence": None,
                    "localizable": bool(d.get("localizable", True)),
                    "verified_by_visual_audit": bool(audit is not None),
                    "note": str(d.get("note") or ""),
                })
            model_used = f"{VLM_MODEL_NAME} + {VISUAL_AUDIT_MODEL}" if audit is not None else VLM_MODEL_NAME

        road_visible_flag = audit["road_visible"] if (audit and "road_visible" in audit) else vlm.get("road_visible", True)
        quality_sufficient_flag = audit["quality_sufficient"] if (audit and "quality_sufficient" in audit) else vlm.get("quality_sufficient", True)
        q_flags = sorted(set((scr.get("quality_flags") or []) + (vlm.get("quality_issues") or []) + ((audit or {}).get("quality_issues") or [])))
        if vlm.get("pavement_wet"):
            if "pavement_wet" not in q_flags:
                q_flags.append("pavement_wet")
        if not road_visible_flag and "road_not_visible" not in q_flags:
            q_flags.append("road_not_visible")

        is_verified_no_pot = bool(audit and audit.get("verified_no_pothole"))
        req_manual_loc = bool(
            not is_verified_no_pot
            and (
                (audit and audit.get("requires_manual_localization"))
                or any(d["category"] == "pothole" and not d.get("localizable", True) for d in drafts)
                or (vlm.get("has_potential_pothole") and not any(d["category"] == "pothole" for d in drafts))
            )
        )

        triage_bucket = _classify_triage_bucket(
            vlm=vlm,
            scr=scr,
            audit=audit,
            drafts=drafts,
            quality_flags=q_flags,
            requires_manual_loc=req_manual_loc,
        )
        if audit and audit.get("triage_override"):
            triage_bucket = str(audit["triage_override"])

        bucket_counts[triage_bucket] += 1
        for d in drafts:
            box_counts_by_cat[d["category"]] += 1

        city_label = f"{mrow.get('city', '')}, {mrow.get('state', '')}".strip(", ")
        city_counts[city_label] += 1
        seq_id = mrow.get("sequence_id", "")
        if seq_id:
            seq_counts[seq_id] += 1

        if vlm:
            summary_stats["visually_analyzed"] += 1
        is_rev_doc = (meta_out := (map_meta_dir / f"{canon_id}.json")).is_file() and json.loads(meta_out.read_text(encoding="utf-8")).get("review_status") == "reviewed"
        if is_rev_doc:
            rev_doc = json.loads(meta_out.read_text(encoding="utf-8"))
            if len(rev_doc.get("pothole_boxes") or []) > 0:
                summary_stats["reviewed_positives"] += 1
            else:
                summary_stats["reviewed_negatives"] += 1
        if triage_bucket in ("strong_pothole_candidate", "high_conf_candidate") and not is_rev_doc:
            summary_stats["strong_positive_candidates"] += 1
            summary_stats["positive_candidates"] += 1
        elif triage_bucket == "potential_pothole_needs_localization" and not is_rev_doc:
            summary_stats["needs_localization"] += 1
            summary_stats["positive_candidates"] += 1
        elif triage_bucket == "uncertain_detection":
            summary_stats["uncertain_images"] += 1
        elif not is_rev_doc:
            summary_stats["retained_negatives"] += 1
        else:
            summary_stats["retained_negatives"] += 1
        if not is_rev_doc:
            summary_stats["pending_reviews"] += 1
        if req_manual_loc:
            summary_stats["requires_manual_localization"] += 1
        if triage_bucket == "quality_issue":
            summary_stats["low_quality_images"] += 1

        draft_cats = {d["category"] for d in drafts}
        primary_neg = ""
        for cand_neg in ("shadow", "repaired_patch", "manhole", "crack", "road_marking", "water_reflection", "other_confusing"):
            if cand_neg in draft_cats:
                primary_neg = "manhole_cover" if cand_neg == "manhole" else cand_neg
                break

        # Canonical unreviewed metadata JSON — NEVER mark human-reviewed, NEVER move AI drafts into pothole_boxes!
        doc = {
            "image_id": canon_id,
            "legacy_image_id": f"mly_{iid}",
            "standardized_id": canon_id,
            "source_filepath": f"data/raw/mapillary/{segment_dir.name}/{mrow['filename']}",
            "image_width": iw,
            "image_height": ih,
            "segment": segment_dir.name,
            "city": mrow.get("city", ""),
            "state": mrow.get("state", ""),
            "latitude": float(mrow["latitude"]) if mrow.get("latitude") else None,
            "longitude": float(mrow["longitude"]) if mrow.get("longitude") else None,
            "captured_at": mrow.get("captured_at", ""),
            "captured_iso": mrow.get("captured_iso", ""),
            "sequence_id": seq_id,
            "creator": mrow.get("creator", ""),
            "source_url": mrow.get("source_url", ""),
            "license": mrow.get("license", "CC BY-SA 4.0"),
            "attribution": mrow.get("attribution", ""),
            "discovery_method": mrow.get("discovery_method", ""),
            "hint_id": mrow.get("hint_id", ""),
            "hint_date": mrow.get("hint_date", ""),
            "days_from_hint": mrow.get("days_from_hint", ""),
            "geographic_overlap_flag": mrow.get("geographic_overlap_flag", "false") == "true",
            "annotation_source": "ai_generated",
            "model_name": model_used,
            "model_version": MODEL_VERSION,
            "review_status": "unreviewed",
            "requires_human_review": True,
            "requires_manual_localization": req_manual_loc,
            "triage_bucket": triage_bucket,
            "road_visible": bool(road_visible_flag),
            "pavement_wet": bool(vlm.get("pavement_wet", False)),
            "pavement_condition": vlm.get("pavement_condition", "dry"),
            "lighting": vlm.get("lighting", "clear_daylight"),
            "perspective": vlm.get("perspective", "forward_vehicle"),
            "quality_sufficient": bool(quality_sufficient_flag),
            "quality_flags": q_flags,
            "laplacian_var": scr.get("laplacian_var"),
            "brightness_mean": scr.get("brightness_mean"),
            "shadows_present": "shadow" in draft_cats,
            "patches_present": "repaired_patch" in draft_cats,
            "manholes_present": "manhole" in draft_cats,
            "uncertain": False,
            "unsuitable": False,
            "unsuitable_reason": "",
            "negative_subcategory": primary_neg,
            "notes": (audit.get("note") if audit and audit.get("note") else ""),
            "pothole_boxes": [],
            "negative_regions": [],
            "draft_ai_boxes": drafts,
            "annotation_version": 1,
            "ground_truth_verified": False,
            "video_id": "",
            "_revision": 1,
        }

        meta_out = map_meta_dir / f"{canon_id}.json"
        # Do NOT overwrite an image that a human has already reviewed or edited!
        if meta_out.is_file():
            try:
                cur_doc = json.loads(meta_out.read_text(encoding="utf-8"))
                if cur_doc.get("review_status") in {"reviewed", "uncertain"} or int(cur_doc.get("_revision", 1)) > 1:
                    continue
            except Exception:
                pass
        tmp_j = meta_out.with_suffix(".json.part")
        tmp_j.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_j.replace(meta_out)

        # Register/update row in data/annotated/mapillary/metadata/annotations.csv without touching segment_001..003!
        existing_csv_rows[canon_id] = {
            "image_id": canon_id,
            "legacy_image_id": f"mly_{iid}",
            "sequence_id": seq_id,
            "split": "candidate",
            "group_id": f"mly_{seq_id}" if seq_id else canon_id,
            "review_status": "unreviewed",
            "pothole_count": "0",
            "shadows_present": str("shadow" in draft_cats).lower(),
            "patches_present": str("repaired_patch" in draft_cats).lower(),
            "manholes_present": str("manhole" in draft_cats).lower(),
            "negative_subcategory": primary_neg,
        }

        proposals_seg4[canon_id] = {
            "source": "mapillary",
            "segment": segment_dir.name,
            "city": mrow.get("city", ""),
            "state": mrow.get("state", ""),
            "annotation_source": "ai_generated",
            "assist_bucket": triage_bucket,
            "model_used": model_used,
            "model_version": MODEL_VERSION,
            "max_conf": None,
            "boxes": drafts,
            "quality_flags": q_flags,
            "near_duplicate": False,
            "requires_manual_localization": req_manual_loc,
            "laplacian_var": scr.get("laplacian_var"),
            "brightness_mean": scr.get("brightness_mean"),
            "note": "AI draft proposal only — unreviewed until human inspection in RoadLens Annotation Studio.",
        }

    # Write annotations.csv atomically
    tmp_csv = ann_csv_path.with_suffix(".csv.part")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for k in sorted(existing_csv_rows):
            w.writerow(existing_csv_rows[k])
    tmp_csv.replace(ann_csv_path)

    # Save segment-specific proposals JSON (kept separate from frozen curated_v1 manifests)
    prop_out = MANIFESTS_DIR / "mapillary_segment_004_ai_proposals.json"
    prop_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = prop_out.with_suffix(".json.part")
    tmp_p.write_text(json.dumps(proposals_seg4, indent=2), encoding="utf-8")
    tmp_p.replace(prop_out)

    report = {
        "segment": segment_dir.name,
        "total_images": len(manifest_rows),
        "retained_images": len(manifest_rows),
        "visually_analyzed": summary_stats["visually_analyzed"],
        "strong_positive_candidates": summary_stats["strong_positive_candidates"],
        "needs_localization": summary_stats["needs_localization"],
        "positive_candidates": summary_stats["positive_candidates"],
        "uncertain_candidates": summary_stats["uncertain_images"],
        "reviewed_positives": summary_stats["reviewed_positives"],
        "reviewed_negatives": summary_stats["reviewed_negatives"],
        "retained_negatives": summary_stats["retained_negatives"],
        "pending_reviews": summary_stats["pending_reviews"],
        "requires_manual_localization": summary_stats["requires_manual_localization"],
        "low_quality_images": summary_stats["low_quality_images"],
        "triage_buckets": dict(sorted(bucket_counts.items())),
        "draft_boxes_by_category": dict(sorted(box_counts_by_cat.items())),
        "city_distribution": dict(sorted(city_counts.items())),
        "unique_sequences": len(seq_counts),
        "proposals_file": str(prop_out.relative_to(PROJECT_ROOT)),
        "annotations_csv": str(ann_csv_path.relative_to(PROJECT_ROOT)),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    rep_p = REPORTS_DIR / "segment_004_analysis_summary.json"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def generate_visual_previews(
    *,
    segment_dir: Path,
    out_dir: Path,
    max_per_bucket: int = 8,
) -> list[Path]:
    """Render annotated visual alignment previews for human/agent verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prop_p = MANIFESTS_DIR / "mapillary_segment_004_ai_proposals.json"
    props = json.loads(prop_p.read_text(encoding="utf-8"))
    by_bucket: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for cid, rec in props.items():
        by_bucket.setdefault(rec.get("assist_bucket", "other"), []).append((cid, rec))

    saved_paths: list[Path] = []
    for bucket in (
        "strong_pothole_candidate",
        "potential_pothole_needs_localization",
        "model_disagreement",
        "shadow_candidate",
        "repaired_patch_candidate",
        "manhole_candidate",
    ):
        items = sorted(
            by_bucket.get(bucket, []),
            key=lambda kv: len(kv[1].get("boxes", [])),
            reverse=True,
        )[:max_per_bucket]
        if not items:
            continue
        for chunk_i in range(0, len(items), 4):
            batch = items[chunk_i : chunk_i + 4]
            cells: list[Image.Image] = []
            max_h = 0
            cw = 1024
            for cid, rec in batch:
                iid = cid.removeprefix("mapillary_")
                img_p = segment_dir / "images" / f"{iid}.jpg"
                with Image.open(img_p) as raw_im:
                    im = raw_im.convert("RGB")
                    iw, ih = im.size
                    dr = ImageDraw.Draw(im)
                    lw = max(3, iw // 450)
                    for b in rec.get("boxes", []):
                        col = PREVIEW_COLORS.get(b["category"], "#F59E0B")
                        x1, y1, x2, y2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
                        dr.rectangle([x1, y1, x2, y2], outline=col, width=lw)
                        dr.text((x1 + 4, max(4, y1 - 18)), f"AI:{b['category']}", fill=col)
                    y0 = int(round(ih * 0.40))
                    cropped = im.crop((0, y0, iw, ih))
                    rh = max(1, int(round((ih - y0) * cw / float(iw))))
                    rs = cropped.resize((cw, rh), Image.Resampling.LANCZOS)
                    hdr = Image.new("RGB", (cw, rh + 24), (15, 23, 42))
                    hdr.paste(rs, (0, 24))
                    ImageDraw.Draw(hdr).text((8, 5), f"{cid} | {rec.get('city')}, {rec.get('state')} | {bucket} | boxes={len(rec.get('boxes', []))}", fill=(248, 250, 252))
                    cells.append(hdr)
                    max_h = max(max_h, hdr.size[1])
            grid = Image.new("RGB", (cw * 2, max_h * 2), (10, 15, 28))
            for i, c in enumerate(cells):
                grid.paste(c, ((i % 2) * cw, (i // 2) * max_h))
            out_p = out_dir / f"preview_{bucket}_{chunk_i // 4:02d}.jpg"
            grid.save(out_p, format="JPEG", quality=88)
            saved_paths.append(out_p)
    return saved_paths
