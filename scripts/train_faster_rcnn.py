"""Reproducible training script for Faster R-CNN (ResNet-50-FPN) pothole detector.

Reads the canonical detector split from `configs/detector.yaml` (so YOLO11n and
Faster R-CNN train and validate on identical images, ROIs, and held-out splits),
evaluates processed validation mAP@50 each epoch, and writes companion `.meta.json`
provenance compatible with `scripts/evaluate.py --original-space`.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import evaluate_predictions_original_space
from src.detector.faster_rcnn import (
    YOLODetectionDataset,
    build_faster_rcnn_resnet50_fpn,
    detection_collate_fn,
)
from src.utils.config import (
    CONFIGS_DIR,
    RUNS_DIR,
    SPLITS_DIR,
    load_yaml_config,
    save_checkpoint_metadata,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_torch_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if str(device).isdigit():
        return f"cuda:{device}"
    return str(device)


def _rel_str(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _load_active_dataset_summary() -> dict[str, Any]:
    summary_path = SPLITS_DIR / "dataset_summary.json"
    if summary_path.exists():
        try:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


@torch.inference_mode()
def evaluate_loader_processed_space(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: str,
    *,
    conf_threshold: float = 0.25,
    conf_floor: float = 0.001,
) -> dict[str, Any]:
    """Evaluate Faster R-CNN directly on processed validation dataloader batches."""
    model.eval()
    preds_by_image: dict[str, list[dict[str, Any]]] = {}
    gt_by_image: dict[str, list[tuple[float, float, float, float]]] = {}

    for images, targets in val_loader:
        gpu_imgs = [im.to(device) for im in images]
        outputs = model(gpu_imgs)
        for tgt, out in zip(targets, outputs):
            key = str(tgt["stem"])
            gt_boxes = [tuple(float(v) for v in row) for row in tgt["boxes"].tolist()]
            gt_by_image[key] = gt_boxes

            boxes = out["boxes"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            img_preds: list[dict[str, Any]] = []
            for (x1, y1, x2, y2), sc, lbl in zip(boxes, scores, labels):
                if int(lbl) == 1 and float(sc) >= conf_floor:
                    img_preds.append(
                        {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2), "conf": float(sc)}
                    )
            preds_by_image[key] = img_preds

    return evaluate_predictions_original_space(
        preds_by_image,
        gt_by_image,
        conf_threshold=conf_threshold,
        conf_floor=conf_floor,
        iou_threshold=0.50,
    )


def main(argv: list[str] | None = None) -> None:
    train_cfg = load_yaml_config("training.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CONFIGS_DIR / "detector.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--trainable-backbone-layers", type=int, default=5)
    parser.add_argument("--experiment-name", type=str, default="fasterrcnn_exp_f_960")
    parser.add_argument("--experiment-profile", type=str, default=None)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "detector" / "fasterrcnn_exp_f.pt")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    data_yaml = load_yaml_config(args.data.name) if args.data.parent.resolve() == CONFIGS_DIR.resolve() else {}
    if not data_yaml:
        import yaml
        data_yaml = yaml.safe_load(args.data.read_text(encoding="utf-8")) or {}

    ds_root = Path(data_yaml.get("path", "data/processed/detector"))
    if not ds_root.is_absolute():
        ds_root = PROJECT_ROOT / ds_root

    train_ds = YOLODetectionDataset(ds_root / "images" / "train", ds_root / "labels" / "train", is_training=True)
    val_ds = YOLODetectionDataset(ds_root / "images" / "val", ds_root / "labels" / "val", is_training=False)
    test_imgs_dir = ds_root / "images" / "test"
    n_test = len([p for p in test_imgs_dir.iterdir() if p.is_file()]) if test_imgs_dir.is_dir() else 0

    dev = _resolve_torch_device(args.device)
    resolved_amp = bool(args.amp and dev.startswith("cuda"))
    ds_summary = _load_active_dataset_summary()
    exp_profile = args.experiment_profile or ds_summary.get("experiment_profile") or train_cfg.get("active_experiment", "unknown")
    exp_spec = (train_cfg.get("experiments") or {}).get(exp_profile, {})
    preproc_mode = ds_summary.get("preprocessing_mode") or exp_spec.get("preprocessing", "roi")
    tile_wide_roi = bool(ds_summary.get("tile_wide_roi") if "tile_wide_roi" in ds_summary else exp_spec.get("tile_wide_roi", False))
    preprocessing_profile = "roi_tiled" if (preproc_mode == "roi" and tile_wide_roi) else preproc_mode
    frozen_info = ds_summary.get("frozen_manifests") or {}

    print(f"[Device] {dev} (AMP={resolved_amp}) | seed={args.seed}")
    print(f"[Dataset] {ds_root} | train={len(train_ds)} | val={len(val_ds)} | test={n_test} | profile={exp_profile} ({preprocessing_profile})")

    if args.dry_run:
        train_boxes = sum(len(train_ds._load_boxes(train_ds.labels_dir / f"{p.stem}.txt", 1000, 1000)) for p in train_ds.image_paths)
        val_boxes = sum(len(val_ds._load_boxes(val_ds.labels_dir / f"{p.stem}.txt", 1000, 1000)) for p in val_ds.image_paths)
        print(f"[Dry-run OK] Parsed train_boxes={train_boxes}, val_boxes={val_boxes} without error.")
        return

    run_dir = RUNS_DIR / "detector" / args.experiment_name
    if run_dir.exists() and not args.overwrite:
        sys.exit(f"ERROR: Run already exists: {run_dir}. Pass --overwrite or use another --experiment-name.")
    if args.output.exists() and not args.overwrite:
        sys.exit(f"ERROR: Output exists: {args.output}. Pass --overwrite or choose another --output.")

    _seed_everything(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=detection_collate_fn,
        pin_memory=dev.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch // 2),
        shuffle=False,
        num_workers=args.workers,
        collate_fn=detection_collate_fn,
        pin_memory=dev.startswith("cuda"),
    )

    model = build_faster_rcnn_resnet50_fpn(
        pretrained=True,
        num_classes=2,
        min_size=args.imgsz,
        max_size=args.imgsz,
        box_score_thresh=0.001,
        box_nms_thresh=0.70,
        box_detections_per_img=300,
        trainable_backbone_layers=args.trainable_backbone_layers,
    ).to(dev)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=resolved_amp)

    best_score = (-1.0, -1.0)
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0
        for images, targets in train_loader:
            gpu_imgs = [im.to(dev) for im in images]
            gpu_tgts = [
                {
                    "boxes": t["boxes"].to(dev),
                    "labels": t["labels"].to(dev),
                }
                for t in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=resolved_amp):
                loss_dict = model(gpu_imgs, gpu_tgts)
                losses = sum(loss for loss in loss_dict.values())
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(losses.item())
            n_steps += 1

        scheduler.step()
        avg_loss = total_loss / max(1, n_steps)
        val_m = evaluate_loader_processed_space(model, val_loader, dev)
        score = (float(val_m["mAP50"]), float(val_m["mAP50_95"]))

        row = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_loss": round(avg_loss, 5),
            "val_mAP50": val_m["mAP50"],
            "val_mAP50_95": val_m["mAP50_95"],
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "val_f1": val_m["f1"],
        }
        history_rows.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"val mAP50={val_m['mAP50']:.4f} mAP50-95={val_m['mAP50_95']:.4f} "
            f"P={val_m['precision']:.4f} R={val_m['recall']:.4f} F1={val_m['f1']:.4f}",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = {**val_m, "best_epoch": epoch}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[Early stopping] No val mAP50 improvement for {args.patience} epochs.")
                break

    csv_path = run_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    ckpt_payload = {
        "architecture": "fasterrcnn_resnet50_fpn",
        "model_state_dict": best_state_dict or {k: v.cpu() for k, v in model.state_dict().items()},
        "num_classes": 2,
        "class_names": {0: "background", 1: "pothole"},
        "input_imgsz": args.imgsz,
        "box_detections_per_img": 300,
        "best_val_metrics": best_val_metrics,
        "training_settings": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(history_rows),
            "batch": args.batch,
            "imgsz": args.imgsz,
            "optimizer": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "trainable_backbone_layers": args.trainable_backbone_layers,
            "amp": resolved_amp,
            "seed": args.seed,
            "device": dev,
        },
    }
    torch.save(ckpt_payload, str(args.output))
    torch.save(ckpt_payload, str(run_dir / "best.pt"))
    print(f"\n[OK] Saved Faster R-CNN checkpoint -> {args.output} (best val mAP50={best_score[0]:.4f})")

    meta_payload = {
        "checkpoint": _rel_str(args.output),
        "architecture": "fasterrcnn_resnet50_fpn",
        "base_model": "torchvision/fasterrcnn_resnet50_fpn_coco_v1",
        "experiment_name": args.experiment_name,
        "experiment_profile": exp_profile,
        "dataset_version": ds_summary.get("dataset_version") or (train_cfg.get("dataset") or {}).get("version", "curated_v1"),
        "data_config": _rel_str(args.data),
        "manifests": {
            "master_manifest": "data/manifests/master_manifest.csv",
            "dataset_summary": "data/splits/dataset_summary.json",
            "frozen_manifest": frozen_info.get("manifest_csv"),
            "frozen_manifest_sha256": frozen_info.get("manifest_sha256"),
            "frozen_summary": frozen_info.get("summary_json"),
        },
        "split_counts": {"train": len(train_ds), "val": len(val_ds), "test": n_test},
        "preprocessing_profile": preprocessing_profile,
        "tile_wide_roi": tile_wide_roi,
        "source_rois": train_cfg.get("source_rois", {}),
        "input_imgsz": args.imgsz,
        "hyperparameters": ckpt_payload["training_settings"],
        "val_metrics": best_val_metrics,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = save_checkpoint_metadata(args.output, meta_payload)
    print(f"[OK] Saved Faster R-CNN metadata -> {meta_path}")


if __name__ == "__main__":
    main()
