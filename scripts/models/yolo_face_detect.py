#!/usr/bin/env python3
"""Standalone CLI endpoint for Character / Face BBox detector (face_yolov8m.pt)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output, resolve_device


def main() -> int:
    ap = base_parser("Run Character / Face BBox detection on image(s)")
    ap.add_argument("--weights", default=str(MODELS_DIR / "detection" / "character-face.pt"))
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = ap.parse_args()

    from ultralytics import YOLO

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    model = YOLO(args.weights)
    results = []
    for img_path in images:
        preds = model.predict(str(img_path), conf=args.conf, device=device, verbose=False)
        boxes = []
        for p in preds:
            for b in p.boxes:
                cls_id = int(b.cls[0])
                boxes.append({
                    "label": p.names.get(cls_id, str(cls_id)),
                    "conf": round(float(b.conf[0]), 4),
                    "xyxy": [round(float(x), 1) for x in b.xyxy[0].tolist()],
                })
        results.append({"file": str(img_path), "faces": boxes})

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
