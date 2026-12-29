#!/usr/bin/env python3
"""Standalone CLI for Isolation Forest Outlier / Anomaly Detector (train & predict)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, base_parser, collect_images, emit_output

sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    ap = base_parser("Isolation Forest Outlier / Anomaly Detector (scikit-learn CPU)")
    ap.add_argument("--train", action="store_true", help="Fit Isolation Forest unsupervised on input images")
    ap.add_argument("--workspace", default="", help="Optional Curator workspace directory")
    ap.add_argument("--contamination", type=float, default=0.05)
    ap.add_argument("--n-estimators", type=int, default=200)
    args = ap.parse_args()

    from curator.config import Settings
    from curator.vision.classical_ml import ClassicalMLService
    from curator.workspace import Workspace

    ws = Workspace(Settings(Path(args.workspace).resolve() if args.workspace else None))
    ws.ensure()
    svc = ClassicalMLService(ws)

    images = collect_images(args.input, recursive=True if args.train else args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    if args.train:
        res = svc.train_isolation_forest(
            image_paths=images,
            contamination=args.contamination,
            n_estimators=args.n_estimators,
        )
        emit_output(res, args.json)
        return 0

    res = svc.predict_isolation_forest(images)
    emit_output(res["items"], args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
