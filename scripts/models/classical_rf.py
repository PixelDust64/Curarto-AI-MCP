#!/usr/bin/env python3
"""Standalone CLI for Random Forest Meta-Classifier (train & predict)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, base_parser, collect_images, emit_output

sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    ap = base_parser("Random Forest Image Classifier (scikit-learn CPU)")
    ap.add_argument("--train", action="store_true", help="Train on labeled subfolders inside input directory")
    ap.add_argument("--workspace", default="", help="Optional Curator workspace directory")
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=16)
    args = ap.parse_args()

    from curator.config import Settings
    from curator.vision.classical_ml import ClassicalMLService
    from curator.workspace import Workspace

    ws = Workspace(Settings(Path(args.workspace).resolve() if args.workspace else None))
    ws.ensure()
    svc = ClassicalMLService(ws)

    if args.train:
        res = svc.train_random_forest(
            dataset_dir=Path(args.input),
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
        )
        emit_output(res, args.json)
        return 0

    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1
    res = svc.predict_random_forest(images)
    emit_output(res["items"], args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
