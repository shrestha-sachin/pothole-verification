"""Preview-first, pothole-first US Mapillary acquisition & 3-stage verification pipeline.

Workflow:
  1. Metadata screening (free): US city bounds, dry season, daylight, non-pano, >=1024px,
     processed-ID dedup, protected val/test sequence isolation.
  2. Temporary in-memory preview screening (`thumb_1024_url` via BytesIO -> never stored on disk):
     OpenCV road-surface sharpness/dryness/asphalt check + 2x2 Road ROI VLM sheet batching
     (including a secondary recall sample of low-CV dry previews so small holes aren't missed).
  3. High-resolution verification & tight localization (`thumb_original_url` temporarily in RAM):
     2-tile Road ROI VLM verification against hard-negative look-alikes + local cavity
     morphology box sanity check -> permanently download ONLY verified retained images.
"""
from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import random
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

from src.data.mapillary_collector import (
    API_BASE,
    MANIFEST_FIELDS,
    MAPILLARY_SEARCH_FIELDS,
    _parse_iso_to_utc,
    _passes_metadata_filter,
    haversine_m,
    load_env_token,
    load_existing_mapillary_state,
    make_http_session,
)
from src.data.municipal_hotspots import EXPANSION_CITIES, fetch_expanded_municipal_hotspots
from src.data.validation import sha256_file
from src.data.mapillary_vision_analyzer import CATEGORY_ALIASES, MODEL_VERSION, VLM_MODEL_NAME, _encode_tile_b64, _nms_boxes
from src.utils.config import ANNOTATED_DIR, MANIFESTS_DIR, PROJECT_ROOT, RAW_DIR, REPORTS_DIR, RESULTS_DIR


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".part", delete=False) as tf:
        tmp = Path(tf.name)
        tf.write(content)
    os.replace(tmp, path)


def _compute_dhash_from_gray(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def screen_road_bytes(img_bytes: bytes) -> Optional[dict[str, Any]]:
    """Run lightweight in-memory MacBook CV quality, dryness, road visibility & distress scoring."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None
    ih, iw = bgr.shape[:2]
    if iw < 480 or ih < 360:
        return None

    scale = min(1.0, 960.0 / max(1, iw))
    small = cv2.resize(bgr, (max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Full-frame sharpness & brightness
    full_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    full_bright = float(np.mean(gray))
    full_std = float(np.std(gray))
    dh = _compute_dhash_from_gray(gray)

    # Lower road surface band (y=50%..92%, x=8%..92%)
    ry1, ry2 = int(sh * 0.50), int(sh * 0.92)
    rx1, rx2 = int(sw * 0.08), int(sw * 0.92)
    r_gray = gray[ry1:ry2, rx1:rx2]
    r_hsv = hsv[ry1:ry2, rx1:rx2]

    road_lap = float(cv2.Laplacian(r_gray, cv2.CV_64F).var())
    road_bright = float(np.mean(r_gray))
    road_std = float(np.std(r_gray))
    road_sat = float(np.mean(r_hsv[:, :, 1]))
    # Include shadowed urban asphalt (V > 12 instead of > 30) so shaded streets aren't false-rejected
    road_asphalt_frac = float(np.mean((r_hsv[:, :, 1] < 72) & (r_hsv[:, :, 2] > 12) & (r_hsv[:, :, 2] < 225)))
    specular_frac = float(np.mean((r_hsv[:, :, 2] > 235) & (r_hsv[:, :, 1] < 40)))
    dark_wet_sheen = float(np.mean((r_hsv[:, :, 2] < 55) & (r_hsv[:, :, 1] < 50)))
    snow_frac = float(np.mean((r_hsv[:, :, 2] > 215) & (r_hsv[:, :, 1] < 30)))

    blur_r = cv2.GaussianBlur(r_gray, (5, 5), 0)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 15))
    bh = cv2.morphologyEx(blur_r, cv2.MORPH_BLACKHAT, se)
    distress_score = float(np.percentile(bh, 98.5) * 0.6 + np.mean(bh > 18) * 100.0)

    flags: list[str] = []
    rejects: list[str] = []
    if road_lap < 50.0 or full_lap < 65.0:
        flags.append("blurry_road")
        rejects.append("blurry_road")
    if road_bright < 26.0 or full_bright < 26.0:
        flags.append("excessively_dark")
        rejects.append("excessively_dark")
    if road_bright > 228.0 or specular_frac > 0.18:
        flags.append("severe_glare_overexposed")
        rejects.append("severe_glare_overexposed")
    if snow_frac > 0.26:
        flags.append("possible_snow_glare")
        rejects.append("possible_snow_glare")
    if road_asphalt_frac < 0.22 or road_sat > 88.0:
        flags.append("insufficient_road_visibility")
        rejects.append("insufficient_road_visibility")
    if specular_frac > 0.09 or (dark_wet_sheen > 0.28 and road_std > 50.0):
        flags.append("possible_wet_or_reflection")
        rejects.append("possible_wet_or_reflection")

    return {
        "usable": len(rejects) == 0,
        "reject_reason": ";".join(rejects),
        "quality_flags": sorted(set(flags)),
        "decoded_width": iw,
        "decoded_height": ih,
        "laplacian_var": round(full_lap, 2),
        "road_laplacian_var": round(road_lap, 2),
        "brightness_mean": round(full_bright, 2),
        "road_brightness_mean": round(road_bright, 2),
        "contrast_std": round(full_std, 2),
        "road_visible_score": round(road_asphalt_frac, 3),
        "wet_glare_score": round(specular_frac, 4),
        "snow_white_ratio": round(snow_frac, 4),
        "pavement_distress_score": round(distress_score, 2),
        "dhash_int": dh,
        "dhash_hex": f"{dh:016x}",
    }


def verify_and_refine_pothole_boxes(img_bgr: np.ndarray, detections: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Validate visual cavity evidence inside predicted pothole boxes & flag manual localization if weak/diffuse.

    Never fabricates a box; if a pothole box is unreasonably wide/diffuse, falls outside road ROI,
    or lacks dark-cavity contrast vs its immediate border ring, keeps `localizable=False` so
    Annotation Studio flags it cleanly for human localization.
    """
    ih, iw = img_bgr.shape[:2]
    # Normalize to max width 960px so the blackhat cavity kernel operates at consistent road scale across 1080p..4K images
    scale = min(1.0, 960.0 / max(1, iw))
    sw, sh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    small_bgr = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 21))
    bh = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, se)

    out: list[dict[str, Any]] = []
    needs_manual = False
    for d in detections:
        x = max(0, min(iw - 1, int(d["x"])))
        y = max(0, min(ih - 1, int(d["y"])))
        w = max(1, min(iw - x, int(d["w"])))
        h = max(1, min(ih - y, int(d["h"])))
        cat = d["category"]
        if cat != "pothole":
            out.append({**d, "x": x, "y": y, "w": w, "h": h})
            continue

        # Must lie on road surface (not upper background/sky y < 40%)
        cy = y + h * 0.5
        if cy < ih * 0.40 or (w > iw * 0.50 and h > ih * 0.35):
            out.append({**d, "x": x, "y": y, "w": w, "h": h, "localizable": False})
            needs_manual = True
            continue

        # Check BOTH the proposed box crop AND its 1.5x expanded surrounding asphalt ring
        sx1, sy1 = max(0, int(round(x * scale))), max(0, int(round(y * scale)))
        sx2, sy2 = min(sw, max(sx1 + 1, int(round((x + w) * scale)))), min(sh, max(sy1 + 1, int(round((y + h) * scale))))
        patch_bh = bh[sy1:sy2, sx1:sx2]
        patch_gray = gray[sy1:sy2, sx1:sx2]
        bh_p95 = float(np.percentile(patch_bh, 95)) if patch_bh.size else 0.0
        pad_x = max(4, (sx2 - sx1) // 2)
        pad_y = max(4, (sy2 - sy1) // 2)
        ex1, ey1 = max(0, sx1 - pad_x), max(0, sy1 - pad_y)
        ex2, ey2 = min(sw, sx2 + pad_x), min(sh, sy2 + pad_y)
        exp_gray = gray[ey1:ey2, ex1:ex2]
        ring_contrast = float(np.percentile(exp_gray, 70) - np.percentile(patch_gray, 15)) if (exp_gray.size and patch_gray.size) else 0.0
        is_loc = bool(d.get("localizable", True)) and (bh_p95 >= 7.0 or ring_contrast >= 12.0) and (w <= iw * 0.25) and (h <= ih * 0.25) and (y + h <= ih * 0.94)
        if not is_loc:
            needs_manual = True
        out.append({**d, "x": x, "y": y, "w": w, "h": h, "localizable": is_loc})

    return out, needs_manual


def _stage2_screen_4up_sheet(
    *,
    items: list[dict[str, Any]],
    api_key: str,
    session: requests.Session,
) -> tuple[list[dict[str, Any]], float]:
    """Pack up to 6 temporary preview crops into one 2x3 Road ROI sheet for ultra-low-cost VLM screening."""
    cw, ch = 840, 384
    hdr_h = 22
    rows_g = max(1, math.ceil(len(items) / 2))
    sheet = Image.new("RGB", (cw * 2, ch * rows_g), (12, 16, 24))
    draw = ImageDraw.Draw(sheet)

    for idx, it in enumerate(items):
        with Image.open(io.BytesIO(it["preview_bytes"])) as raw:
            from PIL import ImageOps
            im = ImageOps.exif_transpose(raw).convert("RGB")
        iw, ih = im.size
        crop = im.crop((0, int(round(ih * 0.44)), iw, int(round(ih * 0.995))))
        crop = crop.resize((cw, ch - hdr_h), Image.Resampling.BILINEAR)
        gx, gy = (idx % 2) * cw, (idx // 2) * ch
        sheet.paste(crop, (gx, gy + hdr_h))
        draw.rectangle([gx, gy, gx + cw - 1, gy + hdr_h - 1], fill=(24, 30, 42))
        draw.text((gx + 8, gy + 4), f"CELL {idx}", fill=(255, 220, 90))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prompt = (
        f"Inspect road pavement cells 0..{len(items)-1} from US forward-facing street cameras.\n"
        "For EACH cell, evaluate carefully:\n"
        "- road_visible (bool): false if mostly sidewalk, park trail, parked wall, inverted, or obstructed.\n"
        "- dry_pavement (bool): false if rain puddles, wet reflective sheen, or snow cover road.\n"
        "- good_quality (bool): false if windshield raindrop blur, severe glare, or motion blur ruins road detail.\n"
        "- distress_level: \"none\" (smooth), \"minor_crack\" (thin/tar cracks only), \"moderate_damage\" (broken pavement edge / severe alligator cavity / possible small pothole), or \"probable_pothole\" (clear open sunken pavement cavity with missing asphalt/concrete).\n"
        "- confusing_feature: \"none|shadow|repaired_patch|manhole|crack|wet_glare\".\n"
        "IMPORTANT: Pure flat tar cracks, alligator cracking without missing chunks, tree shadows, and manholes must NOT be marked probable_pothole.\n"
        "Return strict JSON: {\"cells\":[{\"cell\":0,\"road_visible\":true,\"dry_pavement\":true,\"good_quality\":true,\"distress_level\":\"none\",\"confusing_feature\":\"none\"}]}"
    )

    resp = session.post(
        "https://api.x.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": VLM_MODEL_NAME,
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
        timeout=50,
    )
    if not resp.ok:
        raise RuntimeError(f"xAI Stage-2 HTTP {resp.status_code}: {resp.text[:200]}")
    payload = resp.json()
    cost = float((payload.get("usage") or {}).get("cost_in_usd_ticks", 0)) / 1e10
    parsed = json.loads(payload["choices"][0]["message"]["content"])
    by_cell = {int(c.get("cell", -1)): c for c in (parsed.get("cells") or []) if isinstance(c, dict)}
    return [by_cell.get(i, {}) for i in range(len(items))], cost


def _stage3_verify_highres(
    *,
    image_id: str,
    orig_bytes: bytes,
    api_key: str,
    session: requests.Session,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run high-res 2-tile Road ROI verification & tight box grounding in memory (zero permanent write yet)."""
    arr = np.frombuffer(orig_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Invalid high-res image bytes")

    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    iw, ih = im.size
    y0 = int(round(ih * 0.44))
    y1 = int(round(ih * 0.995))
    tiles = [
        (0, y0, int(round(iw * 0.58)), y1),
        (int(round(iw * 0.42)), y0, iw, y1),
    ]

    tile_results = []
    raw_boxes = []
    total_cost = 0.0

    for tidx, (tx1, ty1, tx2, ty2) in enumerate(tiles):
        crop = im.crop((tx1, ty1, tx2, ty2))
        cw, ch = crop.size
        b64 = _encode_tile_b64(crop, max_side=1280, quality=88)
        prompt = (
            f"Inspect this high-resolution cropped US road pavement tile ({cw}x{ch} px).\n"
            "Inspect ONLY the drivable asphalt/concrete road surface (never cars, houses, lawns, sky, or sidewalks):\n"
            "- \"pothole\": genuine open asphalt/concrete cavities, spalled holes, or sunken pavement breakouts with broken edges.\n"
            "  Do NOT label smooth dark shadows, intact painted lines, manhole covers, flat sealed repaired_patch strips, or thin hairline tar cracks as potholes.\n"
            "- \"repaired_patch\", \"shadow\", \"manhole\", \"crack\", \"road_marking\", \"water_reflection\", \"other_confusing\".\n"
            "Set has_potential_pothole=true and is_genuine_open_pothole=true if a visible pothole or spalled breakout exists; set localizable=false if exact boundary is unclear.\n"
            "Use integer 0..1000 normalized coords [x1,y1,x2,y2] strictly inside THIS cropped tile (tight around the defect).\n"
            "Return strict JSON: {\"road_visible\":true,\"pavement_condition\":\"dry|wet|snow_slush|unclear\",\"lighting\":\"clear_daylight|overcast_daylight|dusk_dark|glare_washed\",\"perspective\":\"forward_vehicle|side_or_angled|obstructed\",\"quality_sufficient\":true,\"quality_issues\":[],\"is_genuine_open_pothole\":false,\"has_potential_pothole\":false,\"uncertain_road_defect\":false,\"detections\":[{\"category\":\"pothole\",\"bbox_xyxy_norm_1000\":[x1,y1,x2,y2],\"localizable\":true,\"note\":\"...\"}]}"
        )
        resp = session.post(
            "https://api.x.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": VLM_MODEL_NAME,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
                    {"type": "text", "text": prompt},
                ]}],
            },
            timeout=60,
        )
        if not resp.ok:
            raise RuntimeError(f"xAI Stage-3 HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        total_cost += float((payload.get("usage") or {}).get("cost_in_usd_ticks", 0)) / 1e10
        parsed = json.loads(payload["choices"][0]["message"]["content"])
        tile_results.append({
            "tile_idx": tidx,
            "road_visible": bool(parsed.get("road_visible", True)),
            "pavement_condition": str(parsed.get("pavement_condition", "dry")),
            "lighting": str(parsed.get("lighting", "clear_daylight")),
            "perspective": str(parsed.get("perspective", "forward_vehicle")),
            "quality_sufficient": bool(parsed.get("quality_sufficient", True)),
            "quality_issues": [str(q) for q in (parsed.get("quality_issues") or [])],
            "has_potential_pothole": bool(parsed.get("has_potential_pothole", False)),
            "is_genuine_open_pothole": bool(parsed.get("is_genuine_open_pothole", False)),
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
            if x2n < x1n: x1n, x2n = x2n, x1n
            if y2n < y1n: y1n, y2n = y2n, y1n
            bx1 = max(0, min(iw - 1, int(round((x1n / 1000.0) * cw)) + tx1))
            by1 = max(0, min(ih - 1, int(round((y1n / 1000.0) * ch)) + ty1))
            bx2 = max(bx1 + 1, min(iw, int(round((x2n / 1000.0) * cw)) + tx1))
            by2 = max(by1 + 1, min(ih, int(round((y2n / 1000.0) * ch)) + ty1))
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 10 or bh < 10 or (bw * bh) > 0.50 * iw * ih:
                continue
            raw_boxes.append({
                "category": cat,
                "x": bx1,
                "y": by1,
                "w": bw,
                "h": bh,
                "localizable": bool(det.get("localizable", True)),
                "note": str(det.get("note") or "")[:200],
            })

    merged = _nms_boxes(raw_boxes, iou_thresh=0.40)
    refined, _ = verify_and_refine_pothole_boxes(bgr, merged)
    # Filter out pothole boxes that substantially overlap a detected manhole cover
    manhole_boxes = [b for b in refined if b["category"] == "manhole"]
    def _box_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
        x1, y1 = max(a["x"], b["x"]), max(a["y"], b["y"])
        x2, y2 = min(a["x"] + a["w"], b["x"] + b["w"]), min(a["y"] + a["h"], b["y"] + b["h"])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        return inter / float(max(1, a["w"] * a["h"] + b["w"] * b["h"] - inter)) if inter > 0 else 0.0

    # Apply per-category cap cleanly
    caps = {"pothole": 6, "repaired_patch": 5, "manhole": 5, "shadow": 5, "crack": 5, "road_marking": 5, "water_reflection": 4, "other_confusing": 4}
    seen_c: Counter[str] = Counter()
    final_boxes = []
    for b in refined:
        c = b["category"]
        if c == "pothole" and any(_box_iou(b, mh) > 0.30 for mh in manhole_boxes):
            continue
        if seen_c[c] >= caps.get(c, 5):
            continue
        seen_c[c] += 1
        final_boxes.append({
            **b,
            "id": f"ai_mly_{image_id}_{len(final_boxes)}",
            "annotation_source": "ai_generated",
            "model_name": VLM_MODEL_NAME,
            "model_version": MODEL_VERSION,
            "confidence": None,
        })

    road_visible = any(t["road_visible"] for t in tile_results)
    pavement_wet = any(t["pavement_condition"] in {"wet", "snow_slush"} for t in tile_results)
    pavement_conds = [t["pavement_condition"] for t in tile_results]
    lightings = [t["lighting"] for t in tile_results]
    perspectives = [t["perspective"] for t in tile_results]
    quality_ok = all(t["quality_sufficient"] for t in tile_results) and ("side_or_angled" not in perspectives) and ("obstructed" not in perspectives)
    q_issues = sorted({q for t in tile_results for q in t["quality_issues"] if q})
    has_pot = any(t["has_potential_pothole"] for t in tile_results) or any(b["category"] == "pothole" for b in final_boxes)
    # Accept when VLM identifies a genuine pothole OR localized cavity box not contradicted by crack-only notes;
    # also preserve potential potholes requiring manual localization rather than discarding positive frames.
    crack_only_words = ("hairline crack", "tar-sealed", "tar crack", "paint stripe", "no open pothole")
    valid_pothole_boxes = [
        b for b in final_boxes
        if b["category"] == "pothole"
        and b["w"] <= iw * 0.42
        and not any(cw in (b.get("note") or "").lower() for cw in crack_only_words)
    ]
    explicit_genuine = any(t["is_genuine_open_pothole"] for t in tile_results)
    explicit_potential = any(t["has_potential_pothole"] for t in tile_results)
    is_genuine = bool(
        (explicit_genuine and (valid_pothole_boxes or explicit_potential))
        or (len(valid_pothole_boxes) > 0 and any(b.get("localizable", True) for b in valid_pothole_boxes))
    )
    needs_manual_loc = bool(
        is_genuine and (not valid_pothole_boxes or not any(b.get("localizable", True) for b in valid_pothole_boxes))
    )

    return {
        "image_id": image_id,
        "image_width": iw,
        "image_height": ih,
        "model_name": VLM_MODEL_NAME,
        "model_version": MODEL_VERSION,
        "analyzed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "api_cost_usd": round(total_cost, 6),
        "road_visible": road_visible,
        "pavement_wet": pavement_wet,
        "pavement_condition": "wet" if "wet" in pavement_conds else ("snow_slush" if "snow_slush" in pavement_conds else pavement_conds[0]),
        "lighting": lightings[0] if lightings else "clear_daylight",
        "perspective": perspectives[0] if perspectives else "forward_vehicle",
        "quality_sufficient": quality_ok,
        "quality_issues": q_issues,
        "is_genuine_open_pothole": is_genuine,
        "has_potential_pothole": has_pot,
        "requires_manual_localization": needs_manual_loc,
        "uncertain_road_defect": any(t["uncertain_road_defect"] for t in tile_results),
        "detections": final_boxes,
    }, bgr


def acquire_verified_potholes(
    *,
    segment_dir: Path = RAW_DIR / "mapillary" / "segment_004",
    target_positives: int = 580,
    max_cost_usd: float = 15.0,
    max_previews: int = 20000,
    max_batches: int = 120,
    max_runtime_sec: int = 3600,
    batch_size: int = 360,
    max_per_city_fraction: float = 0.22,
    max_per_sequence: int = 150,
    min_seq_spacing_m: float = 6.0,
    rdd_conf_thresh: float = 0.025,
    secondary_recall_rate: float = 0.22,
    max_obs_per_cluster: int = 4,
    recheck_moderate_damage: bool = False,
    compare_strategies_only: bool = False,
    refresh_hints: bool = False,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Run resumable preview-first, sequence-prioritized US pothole acquisition until `target_positives` or explicit budget."""
    m_token = load_env_token("MAPILLARY_TOKEN")
    x_key = load_env_token("XAI_API_KEY")

    _tls = threading.local()

    def _m_sess() -> requests.Session:
        s = getattr(_tls, "ms", None)
        if s is None:
            s = make_http_session(m_token)
            _tls.ms = s
        return s

    def _x_sess() -> requests.Session:
        s = getattr(_tls, "xs", None)
        if s is None:
            s = requests.Session()
            _tls.xs = s
        return s

    images_dir = segment_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    vlm_dir = RESULTS_DIR / "cache" / f"{segment_dir.name}_vlm"
    vlm_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir = RESULTS_DIR / "cache" / "thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    processed_p = RESULTS_DIR / "cache" / f"{segment_dir.name}_processed_ids.json"
    processed_index: dict[str, str] = json.loads(processed_p.read_text()) if processed_p.is_file() else {}

    manifest_p = segment_dir / "manifest.csv"
    existing_rows: dict[str, dict[str, Any]] = {}
    seq_points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    city_pos_counts: Counter[str] = Counter()
    city_total_counts: Counter[str] = Counter()
    if manifest_p.is_file():
        with manifest_p.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                iid = r["image_id"]
                existing_rows[iid] = r
                processed_index[iid] = "retained"
                cs = f"{r.get('city', '')}, {r.get('state', '')}"
                city_total_counts[cs] += 1
                if r.get("sequence_id"):
                    try:
                        seq_points[r["sequence_id"]].append((float(r["longitude"]), float(r["latitude"])))
                    except (TypeError, ValueError):
                        pass

    screen_p = segment_dir / "screening_metrics.json"
    screening_metrics: dict[str, Any] = json.loads(screen_p.read_text()) if screen_p.is_file() else {}

    # Load all protected val/test IDs so seeds NEVER come from validation/test splits
    splits_p = PROJECT_ROOT / "data" / "splits" / "detector_splits.json"
    val_test_item_ids: set[str] = set()
    if splits_p.is_file():
        try:
            ds = json.loads(splits_p.read_text())
            for sp in ("val", "test"):
                for item in ds.get(sp, []):
                    sid = item if isinstance(item, str) else str(item.get("image_id") or item.get("id") or "")
                    val_test_item_ids.add(sid.split("_tile")[0])
        except Exception:
            pass

    state = load_existing_mapillary_state(_m_sess())
    val_test_seqs: set[str] = set(state["val_test_sequences"])

    # Count current verified positives from proposals / VLM cache (excluding uncertain_detection)
    props_p = MANIFESTS_DIR / f"mapillary_{segment_dir.name}_ai_proposals.json"
    props = json.loads(props_p.read_text()) if props_p.is_file() else {}
    audit_p = RESULTS_DIR / "cache" / f"{segment_dir.name}_visual_audit.json"
    audit_map = json.loads(audit_p.read_text()) if audit_p.is_file() else {}
    current_pos_ids: set[str] = set()
    seed_pos_seqs: list[tuple[str, str]] = []
    nearby_seed_coords: list[tuple[str, float, float, str]] = []
    for iid, r in existing_rows.items():
        canon_id = f"mapillary_{iid}"
        is_pos = False
        if canon_id in props:
            is_pos = props[canon_id].get("assist_bucket") in ("strong_pothole_candidate", "potential_pothole_needs_localization")
        else:
            vf = vlm_dir / f"{iid}.json"
            aud = audit_map.get(iid) or {}
            if vf.is_file() and not aud.get("verified_no_pothole"):
                vd = json.loads(vf.read_text())
                is_pos = bool(vd.get("road_visible", True) and not vd.get("pavement_wet") and vd.get("quality_sufficient", True) and (vd.get("is_genuine_open_pothole") or vd.get("has_potential_pothole")))
        if is_pos:
            current_pos_ids.add(iid)
            cs = f"{r.get('city', '')}, {r.get('state', '')}"
            city_pos_counts[cs] += 1
            sq = r.get("sequence_id", "")
            if sq and sq not in val_test_seqs:
                seed_pos_seqs.append((cs, sq))
            try:
                if r.get("longitude") and r.get("latitude"):
                    nearby_seed_coords.append((cs, float(r["longitude"]), float(r["latitude"]), sq))
            except (TypeError, ValueError):
                pass

    # Harvest eligible training-source positive seeds from segment_001..003 (strictly non-val/test)
    ann_csv_p = ANNOTATED_DIR / "mapillary" / "metadata" / "annotations.csv"
    if ann_csv_p.is_file():
        with ann_csv_p.open(encoding="utf-8", newline="") as fh:
            for ar in csv.DictReader(fh):
                cid = ar.get("image_id", "")
                if ar.get("split") != "train" or cid in val_test_item_ids:
                    continue
                if int(ar.get("pothole_count") or 0) > 0:
                    sq = ar.get("sequence_id", "")
                    if sq and sq not in val_test_seqs:
                        seed_pos_seqs.append(("", sq))

    protected_ids: set[str] = set(state["existing_ids"]) | set(processed_index.keys())
    existing_coords = list(state["existing_coords"])
    retained_dhashes: dict[str, int] = dict(state["existing_dhashes"])
    retained_sha256: set[str] = set(state["existing_sha256"])
    for iid in existing_rows:
        sm_e = screening_metrics.get(iid) or {}
        if sm_e.get("dhash_int") is not None:
            retained_dhashes[iid] = int(sm_e["dhash_int"])
        p_jpg = images_dir / f"{iid}.jpg"
        if p_jpg.is_file():
            retained_sha256.add(sha256_file(p_jpg))

    hotspots_by_city = fetch_expanded_municipal_hotspots(segment_dir / "municipal_hints_cache.json", refresh=refresh_hints)
    city_centers: dict[str, tuple[float, float]] = {}
    for ckey, hlist in hotspots_by_city.items():
        if hlist:
            city_centers[ckey] = (
                sum(float(h["longitude"]) for h in hlist) / len(hlist),
                sum(float(h["latitude"]) for h in hlist) / len(hlist),
            )

    def _infer_city_key(lon: float, lat: float) -> str:
        best_c, best_d = "Detroit, MI", 1e9
        for ckey, (clon, clat) in city_centers.items():
            d = haversine_m(lon, lat, clon, clat)
            if d < best_d:
                best_d, best_c = d, ckey
        return best_c

    # Separate municipal 311/PCI hints from static corridor hints
    rng = random.Random(2026)
    city_queues: dict[str, list[dict[str, Any]]] = {}
    for ckey, hlist in hotspots_by_city.items():
        c311 = [h for h in hlist if "corridor" not in h["discovery_method"]]
        corr = [h for h in hlist if "corridor" in h["discovery_method"]]
        rng.shuffle(c311)
        rng.shuffle(corr)
        city_queues[ckey] = c311 + corr

    pilot_priors = {
        "Detroit, MI": 2.4, "Buffalo, NY": 2.1, "Pittsburgh, PA": 1.9, "Indianapolis, IN": 1.6,
        "Milwaukee, WI": 1.6, "Cleveland, OH": 1.5, "Minneapolis, MN": 1.4, "Philadelphia, PA": 1.4,
        "Chicago, IL": 1.3, "Cincinnati, OH": 1.3, "Baltimore, MD": 1.3, "St. Louis, MO": 1.3,
        "Kansas City, MO": 1.3, "Flint, MI": 1.4, "Toledo, OH": 1.3, "Akron, OH": 1.3,
        "Columbus, OH": 1.2, "Rochester, NY": 1.3, "Syracuse, NY": 1.3, "Grand Rapids, MI": 1.1,
        "Madison, WI": 1.0, "Appleton, WI": 1.0, "Green Bay, WI": 0.7,
    }
    city_previews_tested: Counter[str] = Counter()
    seq_follow_queue: list[tuple[str, str]] = list(dict.fromkeys(seed_pos_seqs))
    seen_followed_seqs: set[str] = set()
    seq_frame_cache: dict[str, list[dict[str, Any]]] = {}
    nearby_seq_queue: list[tuple[str, float, float, str]] = list(nearby_seed_coords)
    seen_nearby_cells: set[tuple[int, int]] = set()
    neighbor_rescue_pool: list[dict[str, Any]] = []

    # Optional moderate-damage rescue IDs from processed_index
    moderate_rescue_ids: list[str] = []
    if recheck_moderate_damage:
        moderate_rescue_ids = [
            iid for iid, reason in processed_index.items()
            if reason == "rejected_s2b:moderate_damage" and iid not in existing_rows
        ]
        rng.shuffle(moderate_rescue_ids)

    prog_p = REPORTS_DIR / f"{segment_dir.name}_acquisition_progress.json"
    prior_cost = 0.0
    total_previews_analyzed = 0
    total_stage2_flagged = 0
    total_stage3_checked = 0
    total_rejected = 0
    batch_history: list[dict[str, Any]] = []
    prior_strategy_stats: dict[str, dict[str, Any]] = {}
    if prog_p.is_file():
        try:
            prev_prog = json.loads(prog_p.read_text())
            prior_cost = float(prev_prog.get("total_api_cost_usd", 0.0))
            total_previews_analyzed = int(prev_prog.get("total_previews_analyzed", 0))
            total_stage2_flagged = int(prev_prog.get("total_stage2_flagged", 0))
            total_stage3_checked = int(prev_prog.get("total_stage3_checked", 0))
            total_rejected = int(prev_prog.get("total_rejected", 0))
            batch_history = list(prev_prog.get("batches", []))
            prior_strategy_stats = dict(prev_prog.get("strategy_metrics") or {})
        except Exception:
            pass

    run_cost = 0.0
    cumulative_cost = prior_cost
    run_previews = 0
    run_new_positives = 0
    starting_positives = len(current_pos_ids)
    strategy_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "previews_screened": 0,
            "stage2_flagged": 0,
            "stage3_checked": 0,
            "positives_retained": 0,
            "needs_localization": 0,
            "api_cost_usd": 0.0,
            "processing_sec": 0.0,
            "clusters": set(),
        }
    )

    city_cap = max(80, int(math.ceil(target_positives * max_per_city_fraction)))
    candidate_pool: list[dict[str, Any]] = []
    hint_cursor = {c: 0 for c in city_queues}
    stop_reason = "running"
    cluster_counts: Counter[tuple[str, int, int]] = Counter()
    for iid_pos in current_pos_ids:
        rp = existing_rows.get(iid_pos) or {}
        if rp.get("longitude") and rp.get("latitude"):
            cluster_counts[(f"{rp.get('city', '')}, {rp.get('state', '')}", round(float(rp["longitude"]) * 2000), round(float(rp["latitude"]) * 2000))] += 1

    def _build_strategy_summary() -> dict[str, Any]:
        out: dict[str, Any] = {}
        for st_name, st_rec in sorted(strategy_stats.items()):
            prev_n = st_rec["previews_screened"]
            pos_n = st_rec["positives_retained"]
            sec = max(0.01, st_rec["processing_sec"])
            cost_v = st_rec["api_cost_usd"]
            out[st_name] = {
                "previews_screened": prev_n,
                "stage2_flagged": st_rec["stage2_flagged"],
                "stage3_checked": st_rec["stage3_checked"],
                "positives_retained": pos_n,
                "needs_localization": st_rec["needs_localization"],
                "distinct_clusters_est": len(st_rec["clusters"]),
                "acceptance_yield_pct": round(100.0 * pos_n / max(1, prev_n), 2),
                "api_cost_usd": round(cost_v, 4),
                "cost_per_positive_usd": round(cost_v / pos_n, 4) if pos_n > 0 else None,
                "processing_sec": round(sec, 1),
                "positives_per_min": round(60.0 * pos_n / sec, 2),
            }
        return out

    def _flush_state() -> None:
        _atomic_write(processed_p, json.dumps(processed_index, sort_keys=True))
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=manifest_p.parent, suffix=".part", delete=False) as tf:
            tmp = Path(tf.name)
            w = csv.DictWriter(tf, fieldnames=MANIFEST_FIELDS)
            w.writeheader()
            w.writerows(existing_rows.values())
        os.replace(tmp, manifest_p)
        _atomic_write(screen_p, json.dumps(screening_metrics, indent=2))
        prog_obj = {
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "target_positives": target_positives,
            "starting_positives": starting_positives,
            "newly_acquired_positives": run_new_positives,
            "retained_positives": len(current_pos_ids),
            "retained_total_images": len(existing_rows),
            "estimated_physical_pothole_clusters": len(cluster_counts),
            "total_previews_analyzed": total_previews_analyzed,
            "run_previews_analyzed": run_previews,
            "total_stage2_flagged": total_stage2_flagged,
            "total_stage3_checked": total_stage3_checked,
            "total_rejected": total_rejected,
            "run_api_cost_usd": round(run_cost, 4),
            "max_run_cost_usd": round(max_cost_usd, 2),
            "total_api_cost_usd": round(cumulative_cost, 4),
            "cost_per_new_positive_run": round(run_cost / run_new_positives, 4) if run_new_positives > 0 else None,
            "city_positives": dict(city_pos_counts),
            "strategy_metrics": _build_strategy_summary(),
            "prior_strategy_metrics": prior_strategy_stats,
            "stop_reason": stop_reason,
            "batches": batch_history[-30:],
        }
        _atomic_write(prog_p, json.dumps(prog_obj, indent=2))

    # Preload lightweight RDD2022 dashcam pothole detectors on Apple Silicon MPS (CPU fallback)
    rdd_models: list[Any] = []
    try:
        import torch
        from ultralytics import YOLO
        yolo_dev = "mps" if torch.backends.mps.is_available() else "cpu"
        for wname in ("dronefreak_rdd2022-yolov8m.pt", "dronefreak_rdd2022-yolov8s.pt"):
            wp = RESULTS_DIR / "cache" / wname
            if wp.is_file():
                rdd_models.append(YOLO(str(wp)))
        if rdd_models:
            print(f"[Acquirer] Loaded {len(rdd_models)} RDD2022 detectors on device={yolo_dev} (any_conf>={rdd_conf_thresh})", flush=True)
    except Exception as exc:
        yolo_dev = "cpu"
        print(f"[Acquirer] RDD2022 preload skipped ({exc}); using VLM + CV screening.", flush=True)

    def _score_preview_rdd_mps(img_bytes: bytes) -> tuple[float, int]:
        """Run tiled 2-crop Road ROI RDD2022 pothole check (class 3) at permissive recall threshold -> (max_conf, num_hits)."""
        if not rdd_models:
            return 0.0, 0
        try:
            from PIL import ImageOps
            with Image.open(io.BytesIO(img_bytes)) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
            iw, ih = im.size
            t1 = im.crop((0, int(ih * 0.44), int(iw * 0.58), ih))
            t2 = im.crop((int(iw * 0.42), int(ih * 0.44), iw, ih))
            best_c = 0.0
            model_hits = 0
            for ym in rdd_models:
                res = ym.predict([t1, t2], imgsz=640, conf=rdd_conf_thresh, device=yolo_dev, verbose=False)
                m_best = 0.0
                for r in res:
                    if len(r.boxes):
                        for cls_id, cf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                            if int(cls_id) == 3 and float(cf) > m_best:
                                m_best = float(cf)
                if m_best >= rdd_conf_thresh:
                    model_hits += 1
                    best_c = max(best_c, m_best)
            return best_c, model_hits
        except Exception:
            return 0.0, 0

    def _batch_fetch_urls(image_ids: list[str]) -> dict[str, dict[str, str]]:
        """Batch fetch signed Mapillary CDN URLs (40 IDs per request)."""
        urls: dict[str, dict[str, str]] = {}
        for i in range(0, len(image_ids), 40):
            chunk = image_ids[i : i + 40]
            try:
                r = _m_sess().get(
                    API_BASE,
                    params={"ids": ",".join(chunk), "fields": "id,thumb_1024_url,thumb_2048_url,thumb_original_url"},
                    timeout=20,
                )
                if r.ok:
                    data = r.json()
                    if isinstance(data, dict):
                        for k, v in data.items():
                            if isinstance(v, dict):
                                urls[str(v.get("id") or k)] = v
            except Exception:
                continue
        missing = [iid for iid in image_ids if iid not in urls]
        if missing:
            def _one_url(iid: str) -> Optional[tuple[str, dict[str, str]]]:
                try:
                    ru = _m_sess().get(f"{API_BASE}{iid}", params={"fields": "id,thumb_1024_url,thumb_2048_url,thumb_original_url"}, timeout=10)
                    if ru.ok:
                        dj = ru.json()
                        if isinstance(dj, dict) and dj.get("thumb_1024_url"):
                            return iid, dj
                except Exception:
                    pass
                return None
            with ThreadPoolExecutor(max_workers=8) as upool:
                for res_u in upool.map(_one_url, missing[:80]):
                    if res_u:
                        urls[res_u[0]] = res_u[1]
        return urls

    def _fetch_full_sequence(seq_id: str) -> list[dict[str, Any]]:
        if seq_id in seq_frame_cache:
            return seq_frame_cache[seq_id]
        all_items: list[dict[str, Any]] = []
        after = None
        for _ in range(3):
            params: dict[str, Any] = {"sequence_ids": seq_id, "fields": MAPILLARY_SEARCH_FIELDS, "limit": 1000}
            if after:
                params["after"] = after
            try:
                r = _m_sess().get(f"{API_BASE}images", params=params, timeout=22)
                if not r.ok:
                    break
                js = r.json()
                batch = js.get("data", [])
                all_items.extend(batch)
                after = ((js.get("paging") or {}).get("cursors") or {}).get("after")
                if not after or len(batch) < 900:
                    break
            except Exception:
                break
        all_items.sort(key=lambda x: str(x.get("captured_at") or ""))
        seq_frame_cache[seq_id] = all_items
        return all_items

    def _discover_from_sequence(ckey: str, seq_id: str) -> list[dict[str, Any]]:
        if seq_id in seen_followed_seqs or seq_id in val_test_seqs:
            return []
        seen_followed_seqs.add(seq_id)
        items = _fetch_full_sequence(seq_id)
        if not items:
            return []
        # Infer city from sequence coordinates if needed (e.g., segment_003 train seed)
        if not ckey or ", " not in ckey:
            for it in items:
                coords = (it.get("computed_geometry") or {}).get("coordinates")
                if isinstance(coords, list) and len(coords) >= 2:
                    ckey = _infer_city_key(float(coords[0]), float(coords[1]))
                    break
        if not ckey or ", " not in ckey:
            return []
        city, state_s = ckey.split(", ", 1)
        out_cands: list[dict[str, Any]] = []
        pts = list(seq_points.get(seq_id, []))
        for item in items:
            iid = str(item.get("id") or "")
            if not iid or iid in protected_ids:
                continue
            ok, _, parsed = _passes_metadata_filter(item, existing_ids=protected_ids, val_test_sequences=val_test_seqs, existing_coords=existing_coords)
            if not ok:
                protected_ids.add(iid)
                processed_index[iid] = "meta_rejected"
                continue
            if len(pts) >= max_per_sequence:
                break
            if any(haversine_m(parsed["longitude"], parsed["latitude"], plon, plat) < min_seq_spacing_m for plon, plat in pts):
                continue
            protected_ids.add(iid)
            pts.append((parsed["longitude"], parsed["latitude"]))
            out_cands.append({
                "item": item, "parsed": parsed, "city": city, "state": state_s, "city_key": ckey,
                "strategy": "known_seq_follow",
                "hint": {"hint_id": f"seq_{seq_id}", "hint_date": "", "discovery_method": "pothole_sequence_follow"},
                "hint_distance_m": 0.0, "days_from_hint": None, "priority": (-1, 0, -parsed["captured_dt"].year, -parsed["width"]),
            })
        seq_points[seq_id] = pts
        return out_cands[:45]

    def _enqueue_neighbor_frames(ckey: str, seq_id: str, anchor_id: str) -> None:
        if not seq_id or seq_id in val_test_seqs or ", " not in ckey:
            return
        items = _fetch_full_sequence(seq_id)
        if not items:
            return
        idx_anchor = next((i for i, it in enumerate(items) if str(it.get("id") or "") == anchor_id), -1)
        if idx_anchor < 0:
            return
        city, state_s = ckey.split(", ", 1)
        lo, hi = max(0, idx_anchor - 6), min(len(items), idx_anchor + 7)
        for item in items[lo:hi]:
            iid = str(item.get("id") or "")
            if not iid or iid == anchor_id or iid in protected_ids:
                continue
            ok, _, parsed = _passes_metadata_filter(item, existing_ids=protected_ids, val_test_sequences=val_test_seqs, existing_coords=existing_coords)
            if not ok:
                protected_ids.add(iid)
                processed_index[iid] = "meta_rejected"
                continue
            protected_ids.add(iid)
            neighbor_rescue_pool.append({
                "item": item, "parsed": parsed, "city": city, "state": state_s, "city_key": ckey,
                "strategy": "neighbor_frame",
                "hint": {"hint_id": f"nbr_{anchor_id}", "hint_date": "", "discovery_method": "neighbor_frame_expansion"},
                "hint_distance_m": 0.0, "days_from_hint": None, "priority": (-2, 0, -parsed["captured_dt"].year, -parsed["width"]),
            })

    def _discover_nearby_sequences(ckey: str, lon: float, lat: float, anchor_seq: str) -> list[dict[str, Any]]:
        if not ckey or ", " not in ckey:
            ckey = _infer_city_key(lon, lat)
        cell_k = (round(lon * 400), round(lat * 400))
        if cell_k in seen_nearby_cells:
            return []
        seen_nearby_cells.add(cell_k)
        city, state_s = ckey.split(", ", 1)
        dlon, dlat = 0.0026, 0.0020
        bbox = f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"
        try:
            r = _m_sess().get(
                f"{API_BASE}images",
                params={"bbox": bbox, "is_pano": "false", "fields": MAPILLARY_SEARCH_FIELDS, "limit": 120},
                timeout=20,
            )
            items = r.json().get("data", []) if r.ok else []
        except Exception:
            items = []
        out_cands: list[dict[str, Any]] = []
        local_pts: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for item in items:
            iid = str(item.get("id") or "")
            if not iid or iid in protected_ids:
                continue
            ok, _, parsed = _passes_metadata_filter(item, existing_ids=protected_ids, val_test_sequences=val_test_seqs, existing_coords=existing_coords)
            if not ok:
                protected_ids.add(iid)
                processed_index[iid] = "meta_rejected"
                continue
            seq = parsed["sequence_id"]
            if seq == anchor_seq:
                continue
            if seq:
                all_pts = seq_points.get(seq, []) + local_pts.get(seq, [])
                if len(all_pts) >= 24 or any(haversine_m(parsed["longitude"], parsed["latitude"], plon, plat) < 12.0 for plon, plat in all_pts):
                    continue
                local_pts[seq].append((parsed["longitude"], parsed["latitude"]))
            dist_m = haversine_m(lon, lat, parsed["longitude"], parsed["latitude"])
            protected_ids.add(iid)
            out_cands.append({
                "item": item, "parsed": parsed, "city": city, "state": state_s, "city_key": ckey,
                "strategy": "nearby_seq",
                "hint": {"hint_id": f"near_{anchor_seq[:10]}", "hint_date": "", "discovery_method": "nearby_sequence_discovery"},
                "hint_distance_m": round(dist_m, 1), "days_from_hint": None,
                "priority": (0, 0, -parsed["captured_dt"].year, dist_m),
            })
        out_cands.sort(key=lambda x: x["priority"])
        return out_cands[:18]

    def _discover_from_hotspot(ckey: str, hint: dict[str, Any]) -> list[dict[str, Any]]:
        lon, lat = hint["longitude"], hint["latitude"]
        dlon, dlat = 0.0028, 0.0021
        bbox = f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"
        try:
            r = _m_sess().get(
                f"{API_BASE}images",
                params={"bbox": bbox, "is_pano": "false", "fields": MAPILLARY_SEARCH_FIELDS, "limit": 90},
                timeout=20,
            )
            items = r.json().get("data", []) if r.ok else []
        except Exception:
            items = []
        out_cands = []
        hint_dt = _parse_iso_to_utc(hint.get("hint_date")) if hint.get("hint_date") else None
        local_pts: dict[str, list[tuple[float, float]]] = defaultdict(list)
        strat = "corridor" if "corridor" in hint["discovery_method"] else "municipal_hotspot"
        for item in items:
            iid = str(item.get("id") or "")
            if not iid or iid in protected_ids:
                continue
            ok, _, parsed = _passes_metadata_filter(item, existing_ids=protected_ids, val_test_sequences=val_test_seqs, existing_coords=existing_coords)
            if not ok:
                protected_ids.add(iid)
                processed_index[iid] = "meta_rejected"
                continue
            seq = parsed["sequence_id"]
            if seq:
                all_pts = seq_points.get(seq, []) + local_pts.get(seq, [])
                if len(all_pts) >= max_per_sequence:
                    continue
                if any(haversine_m(parsed["longitude"], parsed["latitude"], plon, plat) < 12.0 for plon, plat in all_pts):
                    continue
                local_pts[seq].append((parsed["longitude"], parsed["latitude"]))
            dist_m = haversine_m(lon, lat, parsed["longitude"], parsed["latitude"])
            cap_dt = parsed["captured_dt"]
            days_from = (cap_dt.date() - hint_dt.date()).days if hint_dt else None
            tpen = abs(days_from) if (days_from is not None and -30 <= days_from <= 120) else 250
            protected_ids.add(iid)
            out_cands.append({
                "item": item, "parsed": parsed, "city": hint["city"], "state": hint["state"], "city_key": ckey,
                "strategy": strat,
                "hint": hint, "hint_distance_m": round(dist_m, 1), "days_from_hint": days_from,
                "priority": (1 if parsed["near_existing_segment"] else 0, tpen, -cap_dt.year, dist_m),
            })
        out_cands.sort(key=lambda x: x["priority"])
        return out_cands[:15]

    def _fetch_moderate_rescue_batch(ids_chunk: list[str]) -> list[dict[str, Any]]:
        if not ids_chunk:
            return []
        items_by_id: dict[str, dict[str, Any]] = {}
        for i in range(0, len(ids_chunk), 40):
            part = ids_chunk[i : i + 40]
            try:
                r = _m_sess().get(
                    API_BASE,
                    params={"ids": ",".join(part), "fields": MAPILLARY_SEARCH_FIELDS},
                    timeout=20,
                )
                if r.ok and isinstance(r.json(), dict):
                    items_by_id.update(r.json())
            except Exception:
                continue
        out_c: list[dict[str, Any]] = []
        for iid in ids_chunk:
            it = items_by_id.get(iid)
            if not isinstance(it, dict):
                continue
            coords = (it.get("computed_geometry") or {}).get("coordinates")
            if not isinstance(coords, list) or len(coords) < 2:
                continue
            seq = str(it.get("sequence") or "")
            if seq in val_test_seqs:
                continue
            ok, _, parsed = _passes_metadata_filter(it, existing_ids=set(), val_test_sequences=val_test_seqs, existing_coords=existing_coords)
            if not ok:
                continue
            ckey = _infer_city_key(parsed["longitude"], parsed["latitude"])
            city, state_s = ckey.split(", ", 1)
            out_c.append({
                "item": it, "parsed": parsed, "city": city, "state": state_s, "city_key": ckey,
                "strategy": "moderate_rescue",
                "hint": {"hint_id": "s2b_mod_rescue", "hint_date": "", "discovery_method": "moderate_damage_recheck"},
                "hint_distance_m": 0.0, "days_from_hint": None,
                "priority": (0, 0, -parsed["captured_dt"].year, -parsed["width"]),
            })
        return out_c

    print(
        f"[Acquirer] Starting at {len(current_pos_ids)}/{target_positives} positives | "
        f"run_cost_cap=${max_cost_usd:.2f} (prior=${prior_cost:.2f}) | seed_seqs={len(seq_follow_queue)} | "
        f"mod_rescue={len(moderate_rescue_ids)} | cap/city={city_cap}",
        flush=True,
    )
    run_t0 = time.time()

    for batch_idx in range(1, max_batches + 1):
        if (time.time() - run_t0) >= max_runtime_sec:
            stop_reason = "max_runtime_budget_reached"
            break
        if len(current_pos_ids) >= target_positives:
            stop_reason = "target_positives_reached"
            break
        if run_cost >= max_cost_usd:
            stop_reason = "max_cost_budget_reached"
            break
        if run_previews >= max_previews:
            stop_reason = "max_previews_budget_reached"
            break

        batch_t0 = time.time()
        new_discovered: list[dict[str, Any]] = []

        # Pull moderate-damage rescues first if requested (~140/batch until depleted)
        if moderate_rescue_ids:
            chunk_ids = moderate_rescue_ids[:140]
            moderate_rescue_ids = moderate_rescue_ids[140:]
            new_discovered.extend(_fetch_moderate_rescue_batch(chunk_ids))

        # Pull neighbor_frame expansions around verified positives
        if neighbor_rescue_pool:
            new_discovered.extend(neighbor_rescue_pool[:120])
            neighbor_rescue_pool = neighbor_rescue_pool[120:]

        # Pull pothole-bearing sequences (prioritized!) + nearby sequences + highest-yield city hotspots
        seq_batch: list[tuple[str, str]] = []
        while seq_follow_queue and len(seq_batch) < (4 if compare_strategies_only else 10):
            ck, sq = seq_follow_queue.pop(0)
            if (not ck or city_pos_counts[ck] < city_cap) and sq not in seen_followed_seqs:
                seq_batch.append((ck, sq))

        nearby_batch: list[tuple[str, float, float, str]] = []
        while nearby_seq_queue and len(nearby_batch) < (4 if compare_strategies_only else 8):
            nearby_batch.append(nearby_seq_queue.pop(0))

        eligible_cities = [
            c for c in city_queues
            if hint_cursor[c] < len(city_queues[c]) and city_pos_counts[c] < city_cap
        ]
        if not seq_batch and not nearby_batch and not eligible_cities and not candidate_pool and not new_discovered:
            stop_reason = "candidates_exhausted"
            break

        def _city_score(c: str) -> float:
            tested = city_previews_tested[c]
            pos = city_pos_counts[c]
            emp = (pos + 2.0 * pilot_priors.get(c, 1.0)) / (tested + 35.0)
            ucb = 0.08 * math.sqrt(math.log(max(2, total_previews_analyzed + 2)) / (tested + 5.0))
            return emp + ucb

        eligible_cities.sort(key=_city_score, reverse=True)
        chosen_hotspots = []
        for c in eligible_cities[:14]:
            for _ in range(2 if _city_score(c) > 0.05 else 1):
                if hint_cursor[c] < len(city_queues[c]):
                    chosen_hotspots.append((c, city_queues[c][hint_cursor[c]]))
                    hint_cursor[c] += 1

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_discover_from_sequence, ck, sq) for ck, sq in seq_batch]
            futs.extend(pool.submit(_discover_nearby_sequences, ck, lo, la, sq) for ck, lo, la, sq in nearby_batch)
            futs.extend(pool.submit(_discover_from_hotspot, ck, h) for ck, h in chosen_hotspots)
            for f in as_completed(futs):
                new_discovered.extend(f.result())

        # Dynamically prioritize candidate pool by empirical audited strategy yield
        strat_rank = {"neighbor_frame": 0, "known_seq_follow": 1, "moderate_rescue": 2, "municipal_hotspot": 3, "nearby_seq": 4, "corridor": 5}
        candidate_pool.extend(new_discovered)
        candidate_pool = [c for c in candidate_pool if city_pos_counts[c["city_key"]] < city_cap]
        candidate_pool.sort(key=lambda x: (strat_rank.get(x.get("strategy", "corridor"), 5), x["priority"]))

        if compare_strategies_only:
            # Stratified sampling across active strategies in comparison batches
            by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in candidate_pool:
                by_st[c.get("strategy", "corridor")].append(c)
            batch_cands = []
            rem_pool = []
            per_st = max(25, batch_size // max(1, len(by_st)))
            for st_k, lst in by_st.items():
                batch_cands.extend(lst[:per_st])
                rem_pool.extend(lst[per_st:])
            candidate_pool = rem_pool
        else:
            batch_cands = candidate_pool[:batch_size]
            candidate_pool = candidate_pool[batch_size:]

        if not batch_cands:
            if not seq_batch and not nearby_batch and not eligible_cities and not moderate_rescue_ids:
                stop_reason = "candidates_exhausted"
                break
            continue

        url_map = _batch_fetch_urls([str(c["item"]["id"]) for c in batch_cands])
        for c in batch_cands:
            iid = str(c["item"]["id"])
            if iid in url_map:
                c["item"].update(url_map[iid])

        def _fetch_and_cv(cand: dict[str, Any]) -> Optional[dict[str, Any]]:
            it = cand["item"]
            url = it.get("thumb_1024_url") or it.get("thumb_2048_url") or it.get("thumb_original_url")
            if not url:
                return None
            try:
                rb = _m_sess().get(url, timeout=15)
                if not rb.ok:
                    return None
                scr = screen_road_bytes(rb.content)
                if scr is None:
                    return None
                return {**cand, "preview_bytes": rb.content, "scr": scr}
            except Exception:
                return None

        cv_passed: list[dict[str, Any]] = []
        batch_previews_fetched = 0
        batch_rejected = 0

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            res_list = list(pool.map(_fetch_and_cv, batch_cands))

        dry_pool: list[dict[str, Any]] = []
        for item in res_list:
            if item is None:
                continue
            iid = str(item["item"]["id"])
            ckey = item["city_key"]
            strat = item.get("strategy", "corridor")
            batch_previews_fetched += 1
            total_previews_analyzed += 1
            run_previews += 1
            city_previews_tested[ckey] += 1
            strategy_stats[strat]["previews_screened"] += 1
            scr = item["scr"]
            if not scr["usable"]:
                processed_index[iid] = f"rejected_cv:{scr['reject_reason']}"
                batch_rejected += 1
                total_rejected += 1
                continue
            dh = scr["dhash_int"]
            # Allow multi-angle views inside sequences cleanly; drop only nearly identical frames (hamming <= 4)
            if any((dh ^ edh).bit_count() <= 4 for edh in retained_dhashes.values()):
                processed_index[iid] = "rejected_near_dup"
                batch_rejected += 1
                total_rejected += 1
                continue
            dry_pool.append(item)

        # Permissive Stage-2A ranking (RDD2022 any-model >= rdd_conf_thresh, NO dual-model requirement, never hard-reject by blackhat alone)
        for item in dry_pool:
            iid = str(item["item"]["id"])
            strat = item.get("strategy", "corridor")
            rdd_conf, rdd_hits = _score_preview_rdd_mps(item["preview_bytes"])
            item["rdd_conf"] = round(rdd_conf, 3)
            item["rdd_hits"] = rdd_hits
            is_warm = strat in ("known_seq_follow", "neighbor_frame", "nearby_seq", "moderate_rescue")
            if rdd_hits >= 1 or item["scr"]["pavement_distress_score"] >= 18.0 or is_warm or (rng.random() < secondary_recall_rate):
                cv_passed.append(item)
            else:
                processed_index[iid] = "rejected_low_cv_and_rdd"
                batch_rejected += 1
                total_rejected += 1

        cv_passed.sort(key=lambda x: (strat_rank.get(x.get("strategy", "corridor"), 5) <= 2, x.get("rdd_conf", 0.0), x["scr"]["pavement_distress_score"]), reverse=True)

        # Stage-2B 2x3 Road ROI VLM screening
        groups = [cv_passed[i : i + 6] for i in range(0, len(cv_passed), 6)]
        escalate: list[dict[str, Any]] = []
        batch_s2_flagged = 0
        batch_cost = 0.0

        def _run_group(grp: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
            s2_res, cost = _stage2_screen_4up_sheet(items=grp, api_key=x_key, session=_x_sess())
            return grp, s2_res, cost

        with ThreadPoolExecutor(max_workers=min(10, max(1, len(groups)))) as pool:
            for grp, s2_res, cost in pool.map(_run_group, groups):
                batch_cost += cost
                run_cost += cost
                cumulative_cost += cost
                per_item_cost = cost / max(1, len(grp))
                for cand, cell in zip(grp, s2_res):
                    iid = str(cand["item"]["id"])
                    strat = cand.get("strategy", "corridor")
                    strategy_stats[strat]["api_cost_usd"] += per_item_cost
                    sev = str(cell.get("distress_level", "none"))
                    good = bool(cell.get("road_visible", True)) and bool(cell.get("dry_pavement", True)) and bool(cell.get("good_quality", True))
                    # Removed mandatory dual-RDD agreement! Escalate probable_pothole, moderate_damage, strong single-RDD, or non-none neighbor frames
                    should_esc = good and (
                        sev in ("probable_pothole", "moderate_damage")
                        or cand.get("rdd_conf", 0.0) >= 0.05
                        or (strat in ("neighbor_frame", "known_seq_follow") and sev == "minor_crack" and cand.get("rdd_conf", 0.0) >= rdd_conf_thresh)
                    )
                    if should_esc:
                        cand["stage2"] = cell
                        escalate.append(cand)
                        batch_s2_flagged += 1
                        total_stage2_flagged += 1
                        strategy_stats[strat]["stage2_flagged"] += 1
                    else:
                        processed_index[iid] = f"rejected_s2b:{sev}"
                        batch_rejected += 1
                        total_rejected += 1

        # Stage-3 High-Res Verification (`thumb_original_url` in memory)
        def _run_stage3(cand: dict[str, Any]) -> tuple[dict[str, Any], Optional[dict[str, Any]], Optional[bytes], Optional[np.ndarray], Optional[dict[str, Any]]]:
            if run_cost >= max_cost_usd:
                return cand, None, None, None, None
            it = cand["item"]
            iid = str(it["id"])
            url = it.get("thumb_original_url") or it.get("thumb_2048_url") or it.get("thumb_1024_url")
            if not url:
                try:
                    ru = _m_sess().get(f"{API_BASE}{iid}", params={"fields": "id,thumb_original_url,thumb_2048_url"}, timeout=10)
                    dj = ru.json() if ru.ok else {}
                    url = dj.get("thumb_original_url") or dj.get("thumb_2048_url")
                except Exception:
                    url = None
            if not url:
                return cand, None, None, None, None
            try:
                rb = _m_sess().get(url, timeout=20)
                if not rb.ok:
                    return cand, None, None, None, None
                scr_hr = screen_road_bytes(rb.content)
                if scr_hr is None or not scr_hr["usable"] or scr_hr["decoded_width"] < 1024 or scr_hr["decoded_height"] < 720:
                    return cand, None, None, None, scr_hr
                vlm_res, bgr = _stage3_verify_highres(image_id=iid, orig_bytes=rb.content, api_key=x_key, session=_x_sess())
                return cand, vlm_res, rb.content, bgr, scr_hr
            except Exception:
                return cand, None, None, None, None

        batch_s3_verified = 0
        batch_saved = 0
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(escalate)))) as pool:
            for cand, vlm_res, orig_bytes, bgr, scr_hr in pool.map(_run_stage3, escalate):
                if run_cost >= max_cost_usd:
                    break
                iid = str(cand["item"]["id"])
                strat = cand.get("strategy", "corridor")
                if vlm_res is None or orig_bytes is None or scr_hr is None:
                    processed_index[iid] = "rejected_s3_fetch_or_quality"
                    batch_rejected += 1
                    total_rejected += 1
                    continue
                batch_cost += vlm_res["api_cost_usd"]
                run_cost += vlm_res["api_cost_usd"]
                cumulative_cost += vlm_res["api_cost_usd"]
                total_stage3_checked += 1
                strategy_stats[strat]["stage3_checked"] += 1
                strategy_stats[strat]["api_cost_usd"] += vlm_res["api_cost_usd"]

                accept_pos = (
                    vlm_res["road_visible"]
                    and not vlm_res["pavement_wet"]
                    and vlm_res["quality_sufficient"]
                    and bool(vlm_res.get("is_genuine_open_pothole"))
                    and any(b.get("category") == "pothole" and b.get("localizable", True) for b in (vlm_res.get("detections") or []))
                )
                if not accept_pos:
                    processed_index[iid] = "rejected_s3_no_verified_pothole"
                    batch_rejected += 1
                    total_rejected += 1
                    continue

                parsed = cand["parsed"]
                ckey_cluster = (cand["city_key"], round(parsed["longitude"] * 2000), round(parsed["latitude"] * 2000))
                if cluster_counts[ckey_cluster] >= max_obs_per_cluster:
                    processed_index[iid] = "rejected_cluster_diversity_cap"
                    batch_rejected += 1
                    total_rejected += 1
                    continue

                if len(current_pos_ids) >= target_positives or city_pos_counts[cand["city_key"]] >= city_cap:
                    processed_index[iid] = "skipped_target_or_city_cap"
                    continue

                sha = hashlib.sha256(orig_bytes).hexdigest()
                dh = scr_hr["dhash_int"]
                if sha in retained_sha256 or any((dh ^ edh).bit_count() <= 4 for edh in retained_dhashes.values()):
                    processed_index[iid] = "rejected_s3_duplicate"
                    batch_rejected += 1
                    total_rejected += 1
                    continue

                # PERMANENTLY SAVE ACCEPTED POSITIVE IMAGE ONLY!
                dest = images_dir / f"{iid}.jpg"
                with tempfile.NamedTemporaryFile("wb", dir=images_dir, suffix=".part", delete=False) as tf:
                    tmp_img = Path(tf.name)
                    tf.write(orig_bytes)
                os.replace(tmp_img, dest)

                _atomic_write(vlm_dir / f"{iid}.json", json.dumps(vlm_res, indent=2))
                if bgr is not None:
                    th_im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    th_im.thumbnail((320, 240), Image.Resampling.BILINEAR)
                    th_im.save(thumb_dir / f"mapillary_{iid}.jpg", format="JPEG", quality=82)

                it = cand["item"]
                creator_obj = it.get("creator")
                if isinstance(creator_obj, dict):
                    c_name = str(creator_obj.get("username") or creator_obj.get("id") or "Mapillary contributor")
                    c_id = str(creator_obj.get("id") or "")
                else:
                    c_name, c_id = str(creator_obj or "Mapillary contributor"), ""
                hint = cand["hint"]

                existing_rows[iid] = {
                    "image_id": iid,
                    "filename": f"images/{iid}.jpg",
                    "longitude": f"{parsed['longitude']:.6f}",
                    "latitude": f"{parsed['latitude']:.6f}",
                    "captured_at": str(it.get("captured_at") or ""),
                    "captured_iso": parsed["captured_dt"].isoformat(),
                    "sequence_id": parsed["sequence_id"],
                    "creator": c_name,
                    "creator_id": c_id,
                    "compass_angle": str(it.get("compass_angle") or ""),
                    "distance_from_seed_m": f"{cand['hint_distance_m']:.1f}",
                    "source_url": f"https://www.mapillary.com/app/?pKey={iid}",
                    "license": "CC BY-SA 4.0",
                    "attribution": f"Mapillary contributor {c_name} (pKey={iid}, CC BY-SA 4.0)",
                    "city": cand["city"],
                    "state": cand["state"],
                    "width": str(scr_hr["decoded_width"]),
                    "height": str(scr_hr["decoded_height"]),
                    "is_pano": str(bool(it.get("is_pano", False))).lower(),
                    "camera_type": parsed["camera_type"],
                    "make": str(it.get("make") or ""),
                    "model": str(it.get("model") or ""),
                    "discovery_method": hint["discovery_method"],
                    "hint_id": hint["hint_id"],
                    "hint_date": hint["hint_date"],
                    "days_from_hint": "" if cand["days_from_hint"] is None else str(cand["days_from_hint"]),
                    "hint_distance_m": f"{cand['hint_distance_m']:.1f}",
                    "geographic_overlap_flag": str(bool(parsed["near_existing_segment"])).lower(),
                }
                screening_metrics[iid] = scr_hr
                retained_sha256.add(sha)
                retained_dhashes[iid] = dh
                if parsed["sequence_id"]:
                    seq_points[parsed["sequence_id"]].append((parsed["longitude"], parsed["latitude"]))
                    _enqueue_neighbor_frames(cand["city_key"], parsed["sequence_id"], iid)
                    if parsed["sequence_id"] not in seen_followed_seqs:
                        seq_follow_queue.append((cand["city_key"], parsed["sequence_id"]))
                    nearby_seq_queue.append((cand["city_key"], parsed["longitude"], parsed["latitude"], parsed["sequence_id"]))

                current_pos_ids.add(iid)
                run_new_positives += 1
                cluster_counts[ckey_cluster] += 1
                city_pos_counts[cand["city_key"]] += 1
                city_total_counts[cand["city_key"]] += 1
                processed_index[iid] = "retained"
                strategy_stats[strat]["positives_retained"] += 1
                if vlm_res.get("requires_manual_localization"):
                    strategy_stats[strat]["needs_localization"] += 1
                strategy_stats[strat]["clusters"].add(ckey_cluster)
                batch_s3_verified += 1
                batch_saved += 1

        batch_elapsed = max(0.01, time.time() - batch_t0)
        for st_name in {c.get("strategy", "corridor") for c in batch_cands}:
            strategy_stats[st_name]["processing_sec"] += batch_elapsed / max(1, len({c.get("strategy", "corridor") for c in batch_cands}))

        batch_rep = {
            "batch": batch_idx,
            "previews_analyzed": batch_previews_fetched,
            "stage2_suspected": batch_s2_flagged,
            "stage3_passed": batch_s3_verified,
            "permanently_downloaded": batch_saved,
            "rejected": batch_rejected,
            "batch_yield_pct": round(100.0 * batch_saved / max(1, batch_previews_fetched), 2),
            "batch_cost_usd": round(batch_cost, 4),
            "run_cost_usd": round(run_cost, 4),
            "cumulative_cost_usd": round(cumulative_cost, 4),
            "total_positives": len(current_pos_ids),
            "elapsed_sec": round(batch_elapsed, 1),
        }
        batch_history.append(batch_rep)
        _flush_state()
        print(
            f"[Batch {batch_idx:02d}] previews={batch_previews_fetched} | s2_flag={batch_s2_flagged} "
            f"| s3_pass={batch_s3_verified} | rejected={batch_rejected} | yield={batch_rep['batch_yield_pct']:.1f}% "
            f"| run_cost=${run_cost:.2f}/${max_cost_usd:.2f} | positives={len(current_pos_ids)}/{target_positives}",
            flush=True,
        )

    if stop_reason == "running":
        stop_reason = "max_batches_reached"
    _flush_state()
    return json.loads(prog_p.read_text(encoding="utf-8"))
