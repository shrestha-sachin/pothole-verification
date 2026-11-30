"""CLI entrypoint to collect and screen US Mapillary segment_004 imagery."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mapillary_collector import discover_and_download_segment
from src.utils.config import RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(RAW_DIR / "mapillary" / "segment_004"))
    parser.add_argument("--target-count", type=int, default=500)
    parser.add_argument("--max-per-sequence", type=int, default=6)
    parser.add_argument("--min-seq-spacing-m", type=float, default=25.0)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--refresh-hints", action="store_true")
    args = parser.parse_args()

    summary = discover_and_download_segment(
        output_dir=Path(args.output),
        target_count=args.target_count,
        hints_refresh=args.refresh_hints,
        max_per_sequence=args.max_per_sequence,
        min_seq_spacing_m=args.min_seq_spacing_m,
        max_workers=args.max_workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
