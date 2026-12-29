#!/usr/bin/env python3
"""Standalone CLI for Perceptual Hash (pHash / dHash) and near-duplicate clustering."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, base_parser, collect_images, emit_output

sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    ap = base_parser("Perceptual Hash (pHash / dHash) & Near-Duplicate Clustering")
    ap.add_argument("--workspace", default="", help="Optional Curator workspace directory")
    ap.add_argument("--hash-size", type=int, default=8)
    ap.add_argument("--hamming-threshold", type=int, default=8)
    ap.add_argument("--no-cluster", action="store_true")
    args = ap.parse_args()

    from curator.config import Settings
    from curator.vision.classical_ml import ClassicalMLService
    from curator.workspace import Workspace

    ws = Workspace(Settings(Path(args.workspace).resolve() if args.workspace else None))
    ws.ensure()
    svc = ClassicalMLService(ws)

    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    res = svc.compute_phash(
        images,
        hash_size=args.hash_size,
        hamming_threshold=args.hamming_threshold,
        cluster_duplicates=not args.no_cluster,
    )
    emit_output(res["items"], args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
