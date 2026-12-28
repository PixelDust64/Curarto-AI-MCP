#!/usr/bin/env python3
"""Standalone CLI endpoint for RapidOCR text detection & recognition."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, collect_images, emit_output


def main() -> int:
    ap = base_parser("Run RapidOCR text detection on image(s)")
    args = ap.parse_args()

    from rapidocr import RapidOCR

    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    ocr = RapidOCR()
    results = []
    for img_path in images:
        res = ocr(str(img_path))
        lines = []
        if res and getattr(res, "txts", None):
            boxes = getattr(res, "boxes", None)
            scores = getattr(res, "scores", None)
            for idx, txt in enumerate(res.txts):
                lines.append({
                    "text": str(txt),
                    "conf": round(float(scores[idx]), 4) if scores is not None and idx < len(scores) else None,
                    "box": [[round(float(c), 1) for c in pt] for pt in boxes[idx]] if boxes is not None and idx < len(boxes) else None,
                })
        results.append({"file": str(img_path), "lines": lines})

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
