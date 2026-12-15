"""Generate publication-quality comparative figures for the 4-way evaluation report.

Reads `results/evaluations/comparison_4way_summary.json` and
`results/evaluations/comparison_4way_test_predictions.json` produced by
`scripts/evaluate_comparison.py` and renders clean Matplotlib figures into
`results/reports/visuals/`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import compute_box_iou
from src.utils.config import EVALUATIONS_DIR, REPORTS_DIR


def _plot_4way_metrics(summary: dict[str, Any], out_path: Path) -> None:
    rows = summary["test_4way_results"]
    labels = ["(A)\nYOLO11n", "(B)\nFaster R-CNN", "(C)\nYOLO11n + ViT", "(D)\nFRCNN + ViT"]
    metrics = ["precision", "recall", "f1", "mAP50", "mAP50_95"]
    metric_names = ["Precision", "Recall", "F1-Score", "mAP@0.5", "mAP@0.5:0.95"]
    colors = ["#2b5c8f", "#3f88c5", "#d95f02", "#1b9e77", "#7570b3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(labels))
    width = 0.15
    for idx, (m_key, m_label, col) in enumerate(zip(metrics, metric_names, colors)):
        vals = [float(r.get(m_key, 0.0)) for r in rows]
        offset = (idx - (len(metrics) - 1) / 2.0) * width
        bars = ax1.bar(x + offset, vals, width, label=m_label, color=col, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Score", fontsize=10)
    ax1.set_title("Held-Out Test Detection Metrics (113 Images, 150 Potholes)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)

    # Right panel: Latency vs False Positives per Image
    lats = [float(r.get("latency_ms_mean", 0.0)) for r in rows]
    fpi = [float(r.get("false_positives_per_image", 0.0)) for r in rows]

    bars_lat = ax2.bar(x - 0.18, lats, 0.34, label="Latency (ms/img)", color="#4c72b0")
    ax2.set_ylabel("Mean Latency (ms / img)", color="#4c72b0", fontsize=10)
    ax2.tick_params(axis="y", labelcolor="#4c72b0")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(lats) * 1.25 if lats else 100)
    for b, v in zip(bars_lat, lats):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + max(lats) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color="#24406c")

    ax2_r = ax2.twinx()
    bars_fp = ax2_r.bar(x + 0.18, fpi, 0.34, label="False Positives / img", color="#c44e52", alpha=0.88)
    ax2_r.set_ylabel("False Positives per Image", color="#c44e52", fontsize=10)
    ax2_r.tick_params(axis="y", labelcolor="#c44e52")
    ax2_r.set_ylim(0, max(max(fpi) * 1.28, 0.25))
    for b, v in zip(bars_fp, fpi):
        ax2_r.text(b.get_x() + b.get_width() / 2.0, v + max(max(fpi) * 0.02, 0.008), f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#822226")

    ax2.set_title("Inference Cost vs. False-Positive Burden", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.25)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_vit_tradeoff(summary: dict[str, Any], out_path: Path) -> None:
    curve = summary["vit_tradeoff_curve_test"]
    y_val_thr = summary["val_tuning"]["yolo_vit_pair"]["vit_thresh"]
    f_val_thr = summary["val_tuning"]["frcnn_vit_pair"]["vit_thresh"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    panels = [
        (axes[0], curve["yolo"], f"(C) YOLO11n (det>={curve['yolo_det_conf']:.2f}) + ViT-Small/16", y_val_thr),
        (axes[1], curve["frcnn"], f"(D) Faster R-CNN (det>={curve['frcnn_det_conf']:.2f}) + ViT-Small/16", f_val_thr),
    ]
    for ax, pts, title, chosen_thr in panels:
        thrs = [float(p["vit_thresh"]) for p in pts]
        precs = [float(p["precision"]) for p in pts]
        recs = [float(p["recall"]) for p in pts]
        f1s = [float(p["f1"]) for p in pts]

        ax.plot(thrs, precs, marker="o", linewidth=2.0, label="Precision", color="#1b9e77")
        ax.plot(thrs, recs, marker="s", linewidth=2.0, label="Recall", color="#d95f02")
        ax.plot(thrs, f1s, marker="^", linewidth=2.4, label="F1-Score", color="#2b5c8f")
        ax.axvline(chosen_thr, color="#444444", linestyle="--", linewidth=1.4, label=f"Val-tuned thresh ({chosen_thr:.2f})")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("ViT Pothole Score Threshold", fontsize=9.5)
        ax.set_xlim(-0.03, 0.95)
        ax.set_ylim(0.0, 0.45)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    axes[0].set_ylabel("Metric Value (Held-Out Test)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_verifier_benchmark(summary: dict[str, Any], out_path: Path) -> None:
    vb = summary.get("verifier_crop_benchmark_test", {})
    vit = vb.get("vit_small_dino") or {}
    mb = vb.get("mobilenet_v3_small") or {}
    if not vit or not mb:
        return

    cats = ["Overall Acc", "Overall F1", "Precision", "Recall"]
    mb_vals = [mb["accuracy"], mb["f1"], mb["precision"], mb["recall"]]
    vit_vals = [vit["accuracy"], vit["f1"], vit["precision"], vit["recall"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax1.bar(x - w / 2, mb_vals, w, label="MobileNetV3-Small (Capstone)", color="#6c757d")
    b2 = ax1.bar(x + w / 2, vit_vals, w, label="ViT-Small/16 DINO (Class Ext.)", color="#2b5c8f")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0.70, 1.05)
    ax1.set_title("Held-Out Crop Classification (180 Test Crops)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Breakdown by crop category accuracy
    sub_order = ["pothole", "manhole_cover", "repaired_patch", "crack"]
    sub_labels = ["Pothole\n(n=150)", "Manhole Cover\n(n=14)", "Repaired Patch\n(n=11)", "Crack\n(n=5)"]
    mb_sub = [mb["by_subtype"].get(s, {}).get("correct", 0) / max(1, mb["by_subtype"].get(s, {}).get("total", 1)) for s in sub_order]
    vit_sub = [vit["by_subtype"].get(s, {}).get("correct", 0) / max(1, vit["by_subtype"].get(s, {}).get("total", 1)) for s in sub_order]
    xs = np.arange(len(sub_order))
    b3 = ax2.bar(xs - w / 2, mb_sub, w, label="MobileNetV3-Small", color="#6c757d")
    b4 = ax2.bar(xs + w / 2, vit_sub, w, label="ViT-Small/16 DINO", color="#2b5c8f")
    for bars in (b3, b4):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(sub_labels, fontsize=9, fontweight="bold")
    ax2.set_ylim(0.0, 1.08)
    ax2.set_title("Per-Category Crop Accuracy on Test Set", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _load_master_subcategories() -> dict[str, str]:
    """Read `negative_subcategory` labels from `data/manifests/master_manifest.csv`."""
    import csv

    out: dict[str, str] = {}
    master = PROJECT_ROOT / "data" / "manifests" / "master_manifest.csv"
    if not master.exists():
        return out
    with master.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = f"{row.get('source', '')}:{row.get('source_image_id', '')}"
            sub = (row.get("negative_subcategory") or "").strip().lower()
            if sub:
                out[key] = sub
    return out


def _select_qualitative_examples(qual: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Select real held-out Mapillary/RDD test images covering shadows, patches, covers, and true potholes."""
    y_dc = float(qual["yolo_det_conf"])
    y_vc = float(qual["yolo_vit_thresh"])
    f_dc = float(qual["frcnn_det_conf"])
    f_vc = float(qual["frcnn_vit_thresh"])

    master_subs = _load_master_subcategories()
    images = qual["images"]

    def _score_fp_suppression(rec: dict[str, Any]) -> tuple[int, int, int, float]:
        gts = rec["gt_boxes"]
        y_fps = [p for p in rec["yolo_preds"] if p["conf"] >= y_dc and not any(compute_box_iou((p["x1"], p["y1"], p["x2"], p["y2"]), tuple(g)) >= 0.5 for g in gts)]
        f_fps = [p for p in rec["frcnn_preds"] if p["conf"] >= f_dc and not any(compute_box_iou((p["x1"], p["y1"], p["x2"], p["y2"]), tuple(g)) >= 0.5 for g in gts)]
        suppressed = sum(1 for p in y_fps if p["vit_score"] < y_vc) + sum(1 for p in f_fps if p["vit_score"] < f_vc)
        max_conf = max([p["conf"] for p in (y_fps + f_fps)], default=0.0)
        return (int(len(gts) == 0), suppressed, len(y_fps) + len(f_fps), max_conf)

    chosen: list[tuple[str, str, dict[str, Any]]] = []
    used_keys: set[str] = set()
    for subcat, label in [
        ("shadow", "Hard Negative: Road Shadow"),
        ("repaired_patch", "Hard Negative: Repaired Patch"),
        ("manhole_cover", "Hard Negative: Manhole Cover"),
    ]:
        cands = [
            (k, v) for k, v in images.items()
            if (v.get("neg_subcategory") or master_subs.get(k, "")) == subcat
        ]
        if cands:
            cands.sort(key=lambda kv: _score_fp_suppression(kv[1]), reverse=True)
            k, v = cands[0]
            chosen.append((k, label, v))
            used_keys.add(k)

    # Fourth example: positive image with true potholes detected cleanly
    pos_cands = [(k, v) for k, v in images.items() if v["gt_boxes"] and k not in used_keys]
    if pos_cands:
        def _pos_rank(kv: tuple[str, dict[str, Any]]) -> tuple[int, int]:
            rec = kv[1]
            y_tp = sum(1 for p in rec["yolo_preds"] if p["conf"] >= y_dc and p["vit_score"] >= y_vc and any(compute_box_iou((p["x1"], p["y1"], p["x2"], p["y2"]), tuple(g)) >= 0.5 for g in rec["gt_boxes"]))
            f_tp = sum(1 for p in rec["frcnn_preds"] if p["conf"] >= f_dc and p["vit_score"] >= f_vc and any(compute_box_iou((p["x1"], p["y1"], p["x2"], p["y2"]), tuple(g)) >= 0.5 for g in rec["gt_boxes"]))
            return (y_tp + f_tp, len(rec["gt_boxes"]))
        pos_cands.sort(key=_pos_rank, reverse=True)
        k, v = pos_cands[0]
        chosen.append((k, "Positive Sample: Verified Potholes", v))

    return chosen


def _draw_panel(ax: plt.Axes, rgb: np.ndarray, gts: list[list[float]], preds: list[dict[str, Any]], *, det_conf: float, vit_thresh: float | None, title: str) -> None:
    h, w = rgb.shape[:2]
    # Focus crop gently on lower road half if wide frame so boxes & labels remain readable
    ax.imshow(rgb)
    for gx1, gy1, gx2, gy2 in gts:
        ax.add_patch(patches.Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, linewidth=1.8, edgecolor="#00e5ff", facecolor="none", linestyle="--"))

    shown = [p for p in preds if float(p["conf"]) >= det_conf]
    for p in shown:
        vit_ok = True if vit_thresh is None else float(p.get("vit_score", 0.0)) >= vit_thresh
        is_tp = any(compute_box_iou((p["x1"], p["y1"], p["x2"], p["y2"]), tuple(g)) >= 0.5 for g in gts)
        if vit_thresh is not None and not vit_ok:
            # Suppressed by ViT: dotted yellow-red
            col = "#ff9800"
            ls = ":"
            tag = f"REJ det={p['conf']:.2f}, vit={p['vit_score']:.2f}"
        elif is_tp:
            col = "#00e676"
            ls = "-"
            tag = f"TP det={p['conf']:.2f}" + (f", vit={p['vit_score']:.2f}" if vit_thresh is not None else "")
        else:
            col = "#ff1744"
            ls = "-"
            tag = f"FP det={p['conf']:.2f}" + (f", vit={p['vit_score']:.2f}" if vit_thresh is not None else "")
        ax.add_patch(patches.Rectangle((p["x1"], p["y1"]), p["x2"] - p["x1"], p["y2"] - p["y1"], linewidth=2.0, edgecolor=col, facecolor="none", linestyle=ls))
        ty = max(14, p["y1"] - 4)
        ax.text(p["x1"], ty, tag, fontsize=7.0, color="white", fontweight="bold", bbox={"facecolor": col, "alpha": 0.80, "pad": 1.2, "edgecolor": "none"})

    ax.set_xlim(0, w)
    ax.set_ylim(h, int(h * 0.30))  # show road surface region clearly
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8.5, fontweight="bold")


def _plot_qualitative_grid(qual: dict[str, Any], out_path: Path) -> None:
    examples = _select_qualitative_examples(qual)
    if not examples:
        return
    y_dc = float(qual["yolo_det_conf"])
    y_vc = float(qual["yolo_vit_thresh"])
    f_dc = float(qual["frcnn_det_conf"])
    f_vc = float(qual["frcnn_vit_thresh"])

    n = len(examples)
    fig, axes = plt.subplots(n, 4, figsize=(16.0, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (key, title_prefix, rec) in enumerate(examples):
        bgr = cv2.imread(rec["path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gts = rec["gt_boxes"]
        _draw_panel(axes[row_idx, 0], rgb, gts, rec["yolo_preds"], det_conf=y_dc, vit_thresh=None, title=f"{title_prefix}\n(A) YOLO11n Alone ({key.split(':')[-1]})")
        _draw_panel(axes[row_idx, 1], rgb, gts, rec["yolo_preds"], det_conf=float(qual["yolo_vit_det_conf"]), vit_thresh=y_vc, title="(C) YOLO11n + ViT-Small/16")
        _draw_panel(axes[row_idx, 2], rgb, gts, rec["frcnn_preds"], det_conf=f_dc, vit_thresh=None, title="(B) Faster R-CNN Alone")
        _draw_panel(axes[row_idx, 3], rgb, gts, rec["frcnn_preds"], det_conf=float(qual["frcnn_vit_det_conf"]), vit_thresh=f_vc, title="(D) Faster R-CNN + ViT-Small/16")

    fig.suptitle("Qualitative Comparison on Held-Out Road Images (Cyan=GT, Green=TP, Red=Retained FP, Orange Dotted=Suppressed by ViT)", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=EVALUATIONS_DIR / "comparison_4way_summary.json")
    parser.add_argument("--predictions", type=Path, default=EVALUATIONS_DIR / "comparison_4way_test_predictions.json")
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR / "visuals")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    qual = json.loads(args.predictions.read_text(encoding="utf-8"))

    p1 = args.out_dir / "comparison_4way_metrics.png"
    p2 = args.out_dir / "vit_precision_recall_tradeoff.png"
    p3 = args.out_dir / "verifier_architecture_comparison.png"
    p4 = args.out_dir / "qualitative_hard_negatives.png"

    _plot_4way_metrics(summary, p1)
    _plot_vit_tradeoff(summary, p2)
    _plot_verifier_benchmark(summary, p3)
    _plot_qualitative_grid(qual, p4)

    for p in (p1, p2, p3, p4):
        if p.exists():
            print(f"[OK] Generated {p}")


if __name__ == "__main__":
    main()
