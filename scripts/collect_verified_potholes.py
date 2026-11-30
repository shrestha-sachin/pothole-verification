"""CLI entrypoint for preview-first, pothole-first US Mapillary acquisition."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pothole_first_collector import acquire_verified_potholes
from src.utils.config import RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-dir", default=str(RAW_DIR / "mapillary" / "segment_004"))
    parser.add_argument("--target-positives", type=int, default=580)
    parser.add_argument("--max-cost-usd", type=float, default=12.0, help="Maximum additional API spend (USD) for this run.")
    parser.add_argument("--max-previews", type=int, default=20000)
    parser.add_argument("--max-batches", type=int, default=120)
    parser.add_argument("--max-runtime-sec", type=int, default=3600)
    parser.add_argument("--batch-size", type=int, default=360)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-per-sequence", type=int, default=150)
    parser.add_argument("--min-seq-spacing-m", type=float, default=6.0)
    parser.add_argument("--rdd-conf-thresh", type=float, default=0.025)
    parser.add_argument("--secondary-recall-rate", type=float, default=0.22)
    parser.add_argument("--max-obs-per-cluster", type=int, default=4)
    parser.add_argument("--recheck-moderate-damage", action="store_true")
    parser.add_argument("--compare-strategies-only", action="store_true")
    parser.add_argument("--refresh-hints", action="store_true")
    args = parser.parse_args()

    res = acquire_verified_potholes(
        segment_dir=Path(args.segment_dir),
        target_positives=args.target_positives,
        max_cost_usd=args.max_cost_usd,
        max_previews=args.max_previews,
        max_batches=args.max_batches,
        max_runtime_sec=args.max_runtime_sec,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        max_per_sequence=args.max_per_sequence,
        min_seq_spacing_m=args.min_seq_spacing_m,
        rdd_conf_thresh=args.rdd_conf_thresh,
        secondary_recall_rate=args.secondary_recall_rate,
        max_obs_per_cluster=args.max_obs_per_cluster,
        recheck_moderate_damage=args.recheck_moderate_damage,
        compare_strategies_only=args.compare_strategies_only,
        refresh_hints=args.refresh_hints,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "batches"}, indent=2))


if __name__ == "__main__":
    main()
