"""Unified launcher for the RoadLens Municipal Road Infrastructure Intelligence Platform."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    args = parser.parse_args()

    print(f"RoadLens Municipal Platform listening at http://{args.host}:{args.port}")
    uvicorn.run("src.api.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
