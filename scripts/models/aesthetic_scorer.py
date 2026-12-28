#!/usr/bin/env python3
"""Standalone CLI endpoint for Aesthetic & Quality Scorer (cafeai/cafe_aesthetic)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output, resolve_device


def main() -> int:
    ap = base_parser("Run Aesthetic & Quality Scorer on image(s)")
    ap.add_argument("--model-dir", default=str(MODELS_DIR / "classification" / "aesthetic-scorer"))
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    processor = AutoImageProcessor.from_pretrained(args.model_dir)
    model = AutoModelForImageClassification.from_pretrained(args.model_dir).to(device).eval()
    id2label = model.config.id2label

    results = []
    with torch.inference_mode():
        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            inputs = processor(images=img, return_tensors="pt").to(device)
            probs = torch.softmax(model(**inputs).logits[0], dim=-1).tolist()
            scores = {id2label[i]: round(float(p), 4) for i, p in enumerate(probs)}
            results.append({"file": str(img_path), "scores": scores})

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
