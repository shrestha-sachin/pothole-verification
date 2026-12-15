"""Controlled 4-way comparative evaluation: YOLO11n vs Faster R-CNN +/- ViT-Small/16.

Evaluates configurations strictly against identical original-space images & GT boxes:
  (A) YOLO11n alone
  (B) Faster R-CNN (ResNet-50-FPN) alone
  (C) YOLO11n + ViT-Small/16 DINO verifier
  (D) Faster R-CNN (ResNet-50-FPN) + ViT-Small/16 DINO verifier

Thresholds are selected exclusively on `val`, then locked for one final evaluation
on held-out `test`. Also evaluates standalone verifier performance on `verifier_manifest.csv`
held-out test crops across negative subcategories (repaired_patch, manhole_cover, crack).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import (
    _find_original_image_and_labels,
    _resolve_eval_manifest,
    _resolve_profile_rois,
    compute_box_iou,
    evaluate_predictions_original_space,
)
from src.detector.faster_rcnn import is_faster_rcnn_checkpoint, load_faster_rcnn_checkpoint
from src.detector.inference import predict_frame_detections
from src.preprocessing.roi import DEFAULT_SOURCE_ROIS, apply_roi_crop
from src.utils.config import (
    EVALUATIONS_DIR,
    MANIFESTS_DIR,
    PROJECT_ROOT as CFG_ROOT,
    REPORTS_DIR,
    load_checkpoint_metadata,
    resolve_device,
)
from src.verifier.interface import VerifierInterface
from src.verifier.preprocessing import DEFAULT_PAD_FRAC, extract_padded_crop


def _checkpoint_size_and_params(path: Path) -> dict[str, Any]:
    size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 2) if path.exists() else 0.0
    params = 0
    try:
        if is_faster_rcnn_checkpoint(path):
            w = load_faster_rcnn_checkpoint(path, device="cpu")
            params = sum(p.numel() for p in w.model.parameters())
        else:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                params = sum(int(t.numel()) for t in ckpt["model_state_dict"].values() if hasattr(t, "numel"))
            elif isinstance(ckpt, dict) and ckpt.get("model") is not None:
                params = sum(p.numel() for p in ckpt["model"].parameters())
    except Exception:
        params = 0
    return {"file_size_mb": size_mb, "parameters": int(params), "parameters_millions": round(params / 1e6, 2)}


def _collect_detector_candidates(
    model_path: Path,
    split: str,
    *,
    manifest_path: Path,
    conf_floor: float = 0.001,
    nms_iou: float = 0.70,
    merge_iou: float = 0.50,
    device: str = "auto",
) -> dict[str, Any]:
    """Run detector once down to `conf_floor` and record original-space boxes, GTs, and latencies."""
    ckpt_meta = load_checkpoint_metadata(model_path)
    resolved_profile = ckpt_meta.get("preprocessing_profile", "roi")
    resolved_imgsz = int(ckpt_meta.get("input_imgsz", 960))
    tile_wide = resolved_profile == "roi_tiled" or bool(ckpt_meta.get("tile_wide_roi"))
    rois = _resolve_profile_rois(ckpt_meta)
    resolved_dev = resolve_device(device)

    if is_faster_rcnn_checkpoint(model_path, ckpt_meta):
        model = load_faster_rcnn_checkpoint(
            model_path,
            device=resolved_dev,
            conf_floor=conf_floor,
            nms_iou=nms_iou,
            imgsz=resolved_imgsz,
        )
    else:
        model = YOLO(str(model_path))

    with manifest_path.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == split]
    if not rows:
        raise ValueError(f"No rows for split='{split}' in {manifest_path}")

    preds_by_image: dict[str, list[dict[str, Any]]] = {}
    gt_by_image: dict[str, list[tuple[float, float, float, float]]] = {}
    sources_by_key: dict[str, str] = {}
    subcats_by_key: dict[str, str] = {}
    img_paths_by_key: dict[str, str] = {}
    latencies_ms: list[float] = []
    roi_excluded_total = 0

    seen: set[tuple[str, str]] = set()
    # Warmup on one blank frame
    dummy = np.zeros((resolved_imgsz, resolved_imgsz, 3), dtype=np.uint8)
    _ = predict_frame_detections(model, dummy, conf=0.25, iou=nms_iou, imgsz=resolved_imgsz, device=resolved_dev)

    for r in rows:
        src = r["source"]
        src_img_id = r["source_image_id"]
        if (src, src_img_id) in seen:
            continue
        seen.add((src, src_img_id))

        orig_img_p, orig_lbl_p = _find_original_image_and_labels(src, src_img_id)
        bgr = cv2.imread(str(orig_img_p))
        if bgr is None:
            raise IOError(f"Unreadable image: {orig_img_p}")
        oh, ow = bgr.shape[:2]

        orig_boxes_norm: list[tuple[int, float, float, float, float]] = []
        gt_px: list[tuple[float, float, float, float]] = []
        if orig_lbl_p.exists():
            for ln in orig_lbl_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                parts = ln.split()
                cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                orig_boxes_norm.append((0, cx, cy, bw, bh))
                gt_px.append(((cx - bw / 2.0) * ow, (cy - bh / 2.0) * oh, (cx + bw / 2.0) * ow, (cy + bh / 2.0) * oh))

        key = f"{src}:{src_img_id}"
        sources_by_key[key] = src
        subcats_by_key[key] = r.get("neg_subcategory", "") or ""
        img_paths_by_key[key] = str(orig_img_p)
        gt_by_image[key] = gt_px

        roi = None
        if resolved_profile != "full_frame":
            roi = rois.get(src, DEFAULT_SOURCE_ROIS["rdd2022_usa"])
            with Image.open(orig_img_p) as pil_im:
                roi_check = apply_roi_crop(pil_im, orig_boxes_norm, roi, min_visibility=0.35)
                roi_excluded_total += max(0, len(orig_boxes_norm) - len(roi_check.boxes))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        preds = predict_frame_detections(
            model,
            bgr,
            conf=conf_floor,
            iou=nms_iou,
            imgsz=resolved_imgsz,
            device=resolved_dev,
            roi=roi,
            tile_wide_roi=tile_wide,
            merge_iou=merge_iou,
            target_class_id=0,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds_by_image[key] = preds

    return {
        "preds_by_image": preds_by_image,
        "gt_by_image": gt_by_image,
        "sources_by_key": sources_by_key,
        "subcats_by_key": subcats_by_key,
        "img_paths_by_key": img_paths_by_key,
        "latencies_ms": latencies_ms,
        "roi_excluded_gt_boxes": roi_excluded_total,
    }


def _score_candidates_with_verifier(
    bundle: dict[str, Any],
    verifier: VerifierInterface,
    *,
    min_det_conf: float = 0.05,
) -> dict[str, Any]:
    """Attach `vit_score` once to every candidate box with `conf >= min_det_conf` and time verifier overhead."""
    lat_ms_per_img: list[float] = []
    lat_ms_per_crop: list[float] = []
    scored_preds: dict[str, list[dict[str, Any]]] = {}

    for key, preds in bundle["preds_by_image"].items():
        cands = [p for p in preds if float(p["conf"]) >= min_det_conf]
        if not cands:
            scored_preds[key] = []
            lat_ms_per_img.append(0.0)
            continue

        bgr = cv2.imread(bundle["img_paths_by_key"][key])
        if bgr is None:
            raise IOError(f"Unreadable image: {bundle['img_paths_by_key'][key]}")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_list: list[dict[str, Any]] = []
        for p in cands:
            crop = extract_padded_crop(bgr, (p["x1"], p["y1"], p["x2"], p["y2"]), pad_frac=DEFAULT_PAD_FRAC)
            if crop is None or crop.size == 0:
                score = 0.0
            else:
                score = verifier.score_crop(crop).pothole_score
            out_list.append({**p, "vit_score": float(score)})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lat_ms_per_img.append(elapsed_ms)
        lat_ms_per_crop.append(elapsed_ms / max(1, len(cands)))
        scored_preds[key] = out_list

    return {
        "scored_preds": scored_preds,
        "verifier_latency_ms_mean": round(float(np.mean(lat_ms_per_img)), 2) if lat_ms_per_img else 0.0,
        "verifier_latency_ms_per_crop": round(float(np.mean(lat_ms_per_crop)), 2) if lat_ms_per_crop else 0.0,
    }


def _match_operating_point(
    preds_by_image: dict[str, list[dict[str, Any]]],
    gt_by_image: dict[str, list[tuple[float, float, float, float]]],
    *,
    det_conf: float,
    iou_threshold: float = 0.50,
    vit_threshold: float | None = None,
) -> dict[str, Any]:
    """Match boxes in greedy confidence order and optionally track ViT accept/reject breakdown."""
    total_gt = sum(len(v) for v in gt_by_image.values())
    n_imgs = len(gt_by_image)

    flat: list[tuple[str, dict[str, Any]]] = []
    for k, preds in preds_by_image.items():
        for p in preds:
            if float(p["conf"]) >= det_conf:
                flat.append((k, p))
    flat.sort(key=lambda item: float(item[1]["conf"]), reverse=True)

    # Baseline detector matching at conf >= det_conf
    matched_det: dict[str, set[int]] = {k: set() for k in gt_by_image}
    det_tp = 0
    det_fp = 0
    vit_tp_kept = 0
    vit_tp_rejected = 0
    vit_fp_kept = 0
    vit_fp_removed = 0

    for k, p in flat:
        pbox = (float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"]))
        gts = gt_by_image.get(k, [])
        best_iou = 0.0
        best_gi = -1
        for gi, gbox in enumerate(gts):
            if gi in matched_det[k]:
                continue
            ov = compute_box_iou(pbox, gbox)
            if ov > best_iou:
                best_iou = ov
                best_gi = gi
        is_tp = best_gi >= 0 and best_iou >= iou_threshold
        if is_tp:
            matched_det[k].add(best_gi)
            det_tp += 1
        else:
            det_fp += 1

        if vit_threshold is not None:
            passed_vit = float(p.get("vit_score", 0.0)) >= vit_threshold
            if is_tp and passed_vit:
                vit_tp_kept += 1
            elif is_tp and not passed_vit:
                vit_tp_rejected += 1
            elif not is_tp and passed_vit:
                vit_fp_kept += 1
            else:
                vit_fp_removed += 1

    if vit_threshold is None:
        tp, fp = det_tp, det_fp
    else:
        # Compute standard post-ViT TP/FP re-matching (only kept boxes survive to final predictions)
        kept_preds = {
            k: [p for p in preds if float(p["conf"]) >= det_conf and float(p.get("vit_score", 0.0)) >= vit_threshold]
            for k, preds in preds_by_image.items()
        }
        m_kept = evaluate_predictions_original_space(
            kept_preds,
            gt_by_image,
            conf_threshold=det_conf,
            conf_floor=0.001,
            iou_threshold=iou_threshold,
        )
        tp, fp = int(m_kept["tp"]), int(m_kept["fp"])

    fn = max(0, total_gt - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / total_gt if total_gt > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    out: dict[str, Any] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_positives_per_image": round(fp / max(1, n_imgs), 4),
    }
    if vit_threshold is not None:
        out["detector_tp_before_vit"] = det_tp
        out["detector_fp_before_vit"] = det_fp
        out["false_detections_removed"] = vit_fp_removed
        out["true_potholes_rejected"] = vit_tp_rejected
        out["fp_suppression_rate"] = round(vit_fp_removed / max(1, det_fp), 4)
        out["tp_retention_rate"] = round(vit_tp_kept / max(1, det_tp), 4)
    return out


def _tune_detector_threshold(bundle: dict[str, Any], grid: list[float]) -> tuple[float, list[dict[str, Any]]]:
    sweep: list[dict[str, Any]] = []
    best_conf = grid[0]
    best_key = (-1.0, -1.0)
    for c in grid:
        m = _match_operating_point(bundle["preds_by_image"], bundle["gt_by_image"], det_conf=c)
        sweep.append({"conf": c, **m})
        score = (float(m["f1"]), float(m["precision"]))
        if score > best_key:
            best_key = score
            best_conf = c
    return best_conf, sweep


def _tune_verifier_thresholds(
    scored_preds: dict[str, list[dict[str, Any]]],
    gt_by_image: dict[str, list[tuple[float, float, float, float]]],
    det_grid: list[float],
    vit_grid: list[float],
) -> tuple[float, float, list[dict[str, Any]]]:
    sweep: list[dict[str, Any]] = []
    best_pair = (det_grid[0], vit_grid[0])
    best_key = (-1.0, -1.0)
    for dc in det_grid:
        for vc in vit_grid:
            m = _match_operating_point(scored_preds, gt_by_image, det_conf=dc, vit_threshold=vc)
            sweep.append({"det_conf": dc, "vit_thresh": vc, **m})
            score = (float(m["f1"]), float(m["precision"]))
            if score > best_key:
                best_key = score
                best_pair = (dc, vc)
    return best_pair[0], best_pair[1], sweep


def _evaluate_verifier_crop_benchmark(
    verifier: VerifierInterface,
    manifest_path: Path,
    split: str = "test",
) -> dict[str, Any]:
    """Evaluate verifier directly on labeled verifier_manifest crops (including hard-negative subcategories)."""
    if not manifest_path.exists():
        return {}
    with manifest_path.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("split") == split]
    if not rows:
        return {}

    tp = fp = tn = fn = 0
    by_subtype: dict[str, dict[str, int]] = {}
    lat_ms: list[float] = []
    for r in rows:
        rel_p = r.get("crop_filepath") or r.get("filepath")
        full_p = CFG_ROOT / rel_p if not Path(rel_p).is_absolute() else Path(rel_p)
        bgr = cv2.imread(str(full_p))
        if bgr is None:
            continue
        t0 = time.perf_counter()
        res = verifier.score_crop(bgr)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        is_pos = r["label"].strip().lower() == "pothole"
        pred_pos = res.is_pothole
        sub = (r.get("subtype") or r.get("label") or "unknown").strip().lower()
        sub_stats = by_subtype.setdefault(sub, {"total": 0, "correct": 0, "fp": 0, "fn": 0})
        sub_stats["total"] += 1

        if is_pos and pred_pos:
            tp += 1
            sub_stats["correct"] += 1
        elif not is_pos and pred_pos:
            fp += 1
            sub_stats["fp"] += 1
        elif not is_pos and not pred_pos:
            tn += 1
            sub_stats["correct"] += 1
        else:
            fn += 1
            sub_stats["fn"] += 1

    total = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, total)
    return {
        "checkpoint": verifier._model_version,
        "architecture": verifier.architecture,
        "threshold": verifier.threshold,
        "split": split,
        "total": total,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "latency_ms_per_crop": round(float(np.mean(lat_ms)), 2) if lat_ms else 0.0,
        "by_subtype": by_subtype,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo", type=Path, default=PROJECT_ROOT / "models" / "detector" / "yolo11n_exp_f.pt")
    parser.add_argument("--frcnn", type=Path, default=PROJECT_ROOT / "models" / "detector" / "fasterrcnn_exp_f.pt")
    parser.add_argument("--vit", type=Path, default=PROJECT_ROOT / "models" / "verifier" / "vit_small_dino_v1.pt")
    parser.add_argument("--mobilenet", type=Path, default=PROJECT_ROOT / "models" / "verifier" / "verifier_v2.pt")
    parser.add_argument("--manifest", type=Path, default=MANIFESTS_DIR / "curated_v1_exp_f_balanced_50_50_manifest.csv")
    parser.add_argument("--verifier-manifest", type=Path, default=CFG_ROOT / "data" / "processed" / "verifier" / "verifier_manifest.csv")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--min-cand-conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args(argv)

    EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    det_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    vit_det_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    vit_grid = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]

    print("[1/5] Loading ViT-Small/16 verifier & collecting validation detector predictions...", flush=True)
    vit_verifier = VerifierInterface(args.vit, threshold=0.50, device=args.device)
    if not vit_verifier.is_configured():
        raise RuntimeError(f"Failed to load ViT verifier from {args.vit}")

    yolo_val = _collect_detector_candidates(args.yolo, "val", manifest_path=args.manifest, device=args.device)
    frcnn_val = _collect_detector_candidates(args.frcnn, "val", manifest_path=args.manifest, device=args.device)

    yolo_conf_op, yolo_val_sweep = _tune_detector_threshold(yolo_val, det_grid)
    frcnn_conf_op, frcnn_val_sweep = _tune_detector_threshold(frcnn_val, det_grid)

    print(f"  Val-tuned detector conf thresholds -> YOLO11n: {yolo_conf_op:.2f}, Faster R-CNN: {frcnn_conf_op:.2f}", flush=True)

    yolo_val_vit = _score_candidates_with_verifier(yolo_val, vit_verifier, min_det_conf=args.min_cand_conf)
    frcnn_val_vit = _score_candidates_with_verifier(frcnn_val, vit_verifier, min_det_conf=args.min_cand_conf)

    yolo_vit_det_conf, yolo_vit_thresh, yolo_vit_sweep = _tune_verifier_thresholds(
        yolo_val_vit["scored_preds"], yolo_val["gt_by_image"], vit_det_grid, vit_grid
    )
    frcnn_vit_det_conf, frcnn_vit_thresh, frcnn_vit_sweep = _tune_verifier_thresholds(
        frcnn_val_vit["scored_preds"], frcnn_val["gt_by_image"], vit_det_grid, vit_grid
    )
    # Also compute a single shared ViT threshold if fixing detectors at their own operating conf or best val F1
    shared_vit_thresh = 0.50
    best_shared = -1.0
    for vc in vit_grid:
        my = _match_operating_point(yolo_val_vit["scored_preds"], yolo_val["gt_by_image"], det_conf=yolo_conf_op, vit_threshold=vc)
        mf = _match_operating_point(frcnn_val_vit["scored_preds"], frcnn_val["gt_by_image"], det_conf=frcnn_conf_op, vit_threshold=vc)
        avg_f1 = (my["f1"] + mf["f1"]) / 2.0
        if avg_f1 > best_shared:
            best_shared = avg_f1
            shared_vit_thresh = vc

    print(
        f"  Val-tuned ViT pairs -> (C) YOLO: det={yolo_vit_det_conf:.2f}, vit={yolo_vit_thresh:.2f} | "
        f"(D) FRCNN: det={frcnn_vit_det_conf:.2f}, vit={frcnn_vit_thresh:.2f} | shared vit={shared_vit_thresh:.2f}",
        flush=True,
    )

    print("[2/5] Running locked held-out test evaluation on identical 113 images...", flush=True)
    yolo_test = _collect_detector_candidates(args.yolo, "test", manifest_path=args.manifest, device=args.device)
    frcnn_test = _collect_detector_candidates(args.frcnn, "test", manifest_path=args.manifest, device=args.device)

    yolo_test_vit = _score_candidates_with_verifier(yolo_test, vit_verifier, min_det_conf=args.min_cand_conf)
    frcnn_test_vit = _score_candidates_with_verifier(frcnn_test, vit_verifier, min_det_conf=args.min_cand_conf)

    # Full mAP (down to conf_floor=0.001) + operating point metrics on test
    def _assemble_config(
        label: str,
        bundle: dict[str, Any],
        ckpt_path: Path,
        det_conf: float,
        vit_bundle: dict[str, Any] | None = None,
        vit_thresh: float | None = None,
    ) -> dict[str, Any]:
        if vit_bundle is None or vit_thresh is None:
            preds_for_map = bundle["preds_by_image"]
            op_metrics = _match_operating_point(preds_for_map, bundle["gt_by_image"], det_conf=det_conf, iou_threshold=args.iou)
            map_metrics = evaluate_predictions_original_space(
                preds_for_map,
                bundle["gt_by_image"],
                conf_threshold=det_conf,
                conf_floor=0.001,
                iou_threshold=args.iou,
                roi_excluded_gt_count=bundle["roi_excluded_gt_boxes"],
            )
            lat_mean = round(float(np.mean(bundle["latencies_ms"])), 2)
            lat_p95 = round(float(np.percentile(bundle["latencies_ms"], 95)), 2)
            sp = _checkpoint_size_and_params(ckpt_path)
        else:
            # Verified predictions: retain boxes with conf >= min_cand_conf and vit_score >= vit_thresh, scored by det_conf * vit_score for PR ranking
            filtered_for_map: dict[str, list[dict[str, Any]]] = {}
            for k, plist in vit_bundle["scored_preds"].items():
                filtered_for_map[k] = [
                    {**p, "conf": float(p["conf"]) * float(p["vit_score"]) if float(p["vit_score"]) >= vit_thresh else 0.0}
                    for p in plist
                    if float(p["vit_score"]) >= vit_thresh
                ]
            # Standard PR ranking over retained boxes (conf >= min_cand_conf and vit_score >= vit_thresh)
            retained_preds = {
                k: [
                    {**p, "conf": float(p["conf"])}
                    for p in plist
                    if float(p["vit_score"]) >= vit_thresh
                ]
                for k, plist in vit_bundle["scored_preds"].items()
            }
            map_metrics = evaluate_predictions_original_space(
                retained_preds,
                bundle["gt_by_image"],
                conf_threshold=det_conf,
                conf_floor=0.001,
                iou_threshold=args.iou,
                roi_excluded_gt_count=bundle["roi_excluded_gt_boxes"],
            )
            op_metrics = _match_operating_point(
                vit_bundle["scored_preds"],
                bundle["gt_by_image"],
                det_conf=det_conf,
                iou_threshold=args.iou,
                vit_threshold=vit_thresh,
            )
            det_lat = float(np.mean(bundle["latencies_ms"]))
            n_cands_op = sum(
                1 for plist in vit_bundle["scored_preds"].values() for p in plist if float(p["conf"]) >= det_conf
            )
            avg_cands_per_img = n_cands_op / max(1, len(bundle["gt_by_image"]))
            vit_lat = avg_cands_per_img * float(vit_bundle.get("verifier_latency_ms_per_crop", 0.0))
            lat_mean = round(det_lat + vit_lat, 2)
            lat_p95 = round(float(np.percentile(bundle["latencies_ms"], 95)) + vit_lat, 2)
            det_sp = _checkpoint_size_and_params(ckpt_path)
            vit_sp = _checkpoint_size_and_params(args.vit)
            sp = {
                "file_size_mb": round(det_sp["file_size_mb"] + vit_sp["file_size_mb"], 2),
                "detector_size_mb": det_sp["file_size_mb"],
                "verifier_size_mb": vit_sp["file_size_mb"],
                "parameters": det_sp["parameters"] + vit_sp["parameters"],
                "parameters_millions": round((det_sp["parameters"] + vit_sp["parameters"]) / 1e6, 2),
            }

        return {
            "config": label,
            "det_conf": det_conf,
            "vit_threshold": vit_thresh,
            "mAP50": map_metrics["mAP50"],
            "mAP50_95": map_metrics["mAP50_95"],
            **op_metrics,
            "latency_ms_mean": lat_mean,
            "latency_ms_p95": lat_p95,
            **sp,
        }

    test_configs = [
        _assemble_config("(A) YOLO11n alone", yolo_test, args.yolo, det_conf=yolo_conf_op),
        _assemble_config("(B) Faster R-CNN alone", frcnn_test, args.frcnn, det_conf=frcnn_conf_op),
        _assemble_config("(C) YOLO11n + ViT-Small/16", yolo_test, args.yolo, det_conf=yolo_vit_det_conf, vit_bundle=yolo_test_vit, vit_thresh=yolo_vit_thresh),
        _assemble_config("(D) Faster R-CNN + ViT-Small/16", frcnn_test, args.frcnn, det_conf=frcnn_vit_det_conf, vit_bundle=frcnn_test_vit, vit_thresh=frcnn_vit_thresh),
    ]

    # Also record fair ablation using same detector operating conf + shared ViT threshold
    ablation_fixed_det = [
        _assemble_config("(C') YOLO11n@op + ViT@shared", yolo_test, args.yolo, det_conf=yolo_conf_op, vit_bundle=yolo_test_vit, vit_thresh=shared_vit_thresh),
        _assemble_config("(D') Faster R-CNN@op + ViT@shared", frcnn_test, args.frcnn, det_conf=frcnn_conf_op, vit_bundle=frcnn_test_vit, vit_thresh=shared_vit_thresh),
    ]

    # PR trade-off sweep of ViT threshold at fixed candidate conf on val & test (for plotting!)
    vit_tradeoff_test = {
        "yolo_det_conf": yolo_vit_det_conf,
        "frcnn_det_conf": frcnn_vit_det_conf,
        "yolo": [
            {"vit_thresh": vt, **_match_operating_point(yolo_test_vit["scored_preds"], yolo_test["gt_by_image"], det_conf=yolo_vit_det_conf, vit_threshold=vt)}
            for vt in [0.0] + vit_grid
        ],
        "frcnn": [
            {"vit_thresh": vt, **_match_operating_point(frcnn_test_vit["scored_preds"], frcnn_test["gt_by_image"], det_conf=frcnn_vit_det_conf, vit_threshold=vt)}
            for vt in [0.0] + vit_grid
        ],
    }

    print("[3/5] Evaluating standalone verifiers (ViT-Small/16 vs MobileNetV3-Small) on held-out test crops...", flush=True)
    vit_crop_bench = _evaluate_verifier_crop_benchmark(vit_verifier, args.verifier_manifest, split="test")
    mobilenet_crop_bench = {}
    if args.mobilenet.exists():
        mb_verifier = VerifierInterface(args.mobilenet, threshold=0.50, device=args.device)
        if mb_verifier.is_configured():
            mobilenet_crop_bench = _evaluate_verifier_crop_benchmark(mb_verifier, args.verifier_manifest, split="test")

    # Save qualitative raw prediction artifacts for downstream visual figures
    print("[4/5] Saving qualitative predictions & detailed JSON report...", flush=True)
    qual_payload = {
        "yolo_det_conf": yolo_conf_op,
        "frcnn_det_conf": frcnn_conf_op,
        "yolo_vit_det_conf": yolo_vit_det_conf,
        "yolo_vit_thresh": yolo_vit_thresh,
        "frcnn_vit_det_conf": frcnn_vit_det_conf,
        "frcnn_vit_thresh": frcnn_vit_thresh,
        "images": {
            k: {
                "source": yolo_test["sources_by_key"][k],
                "neg_subcategory": yolo_test["subcats_by_key"][k],
                "path": yolo_test["img_paths_by_key"][k],
                "gt_boxes": yolo_test["gt_by_image"][k],
                "yolo_preds": [p for p in yolo_test_vit["scored_preds"].get(k, [])],
                "frcnn_preds": [p for p in frcnn_test_vit["scored_preds"].get(k, [])],
            }
            for k in sorted(yolo_test["gt_by_image"].keys())
        },
    }
    (EVALUATIONS_DIR / "comparison_4way_test_predictions.json").write_text(json.dumps(qual_payload, indent=2), encoding="utf-8")

    summary = {
        "manifest": str(args.manifest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "val_tuning": {
            "yolo_conf_op": yolo_conf_op,
            "frcnn_conf_op": frcnn_conf_op,
            "yolo_vit_pair": {"det_conf": yolo_vit_det_conf, "vit_thresh": yolo_vit_thresh},
            "frcnn_vit_pair": {"det_conf": frcnn_vit_det_conf, "vit_thresh": frcnn_vit_thresh},
            "shared_vit_thresh": shared_vit_thresh,
            "yolo_val_sweep": yolo_val_sweep,
            "frcnn_val_sweep": frcnn_val_sweep,
        },
        "test_4way_results": test_configs,
        "test_fixed_op_ablation": ablation_fixed_det,
        "vit_tradeoff_curve_test": vit_tradeoff_test,
        "verifier_crop_benchmark_test": {
            "vit_small_dino": vit_crop_bench,
            "mobilenet_v3_small": mobilenet_crop_bench,
        },
    }
    out_json = EVALUATIONS_DIR / "comparison_4way_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[5/5] Saved 4-way comparative results -> {out_json}", flush=True)
    for row in test_configs:
        print(
            f"  {row['config']:34s} | mAP50={row['mAP50']:.4f} | mAP50-95={row['mAP50_95']:.4f} | "
            f"P={row['precision']:.4f} | R={row['recall']:.4f} | F1={row['f1']:.4f} | "
            f"lat={row['latency_ms_mean']:.1f}ms | {row['file_size_mb']:.1f}MB",
            flush=True,
        )


if __name__ == "__main__":
    main()
