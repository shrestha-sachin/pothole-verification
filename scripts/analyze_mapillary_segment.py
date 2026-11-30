"""CLI to run VLM analysis, ruled contact sheet export, canonical draft generation, and previews."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mapillary_vision_analyzer import (
    build_ruled_contact_sheets,
    generate_visual_previews,
    materialize_segment_annotations,
    run_batch_vlm_analysis,
)
from src.utils.config import RAW_DIR, RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-dir", default=str(RAW_DIR / "mapillary" / "segment_004"))
    parser.add_argument("--mode", choices=["vlm", "sheets", "materialize", "previews", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--audit-json", default=str(RESULTS_DIR / "cache" / "segment_004_visual_audit.json"))
    args = parser.parse_args()

    seg_dir = Path(args.segment_dir)
    if args.mode in ("vlm", "all"):
        res = run_batch_vlm_analysis(segment_dir=seg_dir, limit=args.limit, max_workers=args.max_workers)
        print("=== VLM Analysis ===")
        print(json.dumps(res, indent=2))

    if args.mode in ("materialize", "all"):
        rep = materialize_segment_annotations(segment_dir=seg_dir, visual_audit_path=Path(args.audit_json))
        print("=== Materialized Canonical Drafts ===")
        print(json.dumps(rep, indent=2))

    if args.mode == "sheets":
        vlm_dir = RESULTS_DIR / "cache" / f"{seg_dir.name}_vlm"
        all_ids = sorted(p.stem for p in (seg_dir / "images").glob("*.jpg"))
        sheets = build_ruled_contact_sheets(
            segment_dir=seg_dir,
            image_ids=all_ids[: args.limit] if args.limit else all_ids,
            out_dir=RESULTS_DIR / "cache" / f"{seg_dir.name}_sheets",
        )
        print(f"Generated {len(sheets)} 2x2 ruled contact sheets.")

    if args.mode in ("previews", "all"):
        previews = generate_visual_previews(
            segment_dir=seg_dir,
            out_dir=PROJECT_ROOT / "results" / "reports" / f"{seg_dir.name}_previews",
        )
        print(f"Generated {len(previews)} visual preview sheets.")


if __name__ == "__main__":
    main()
