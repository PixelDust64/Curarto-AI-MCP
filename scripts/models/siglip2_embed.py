#!/usr/bin/env python3
"""Standalone CLI endpoint for SigLIP2 Semantic Embeddings."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output, resolve_device


def main() -> int:
    ap = base_parser("Extract L2-normalized SigLIP2 embeddings from image(s)")
    ap.add_argument("--model-dir", default=str(MODELS_DIR / "embeddings" / "siglip2"))
    ap.add_argument("--save-npy", default="", help="Optional .npy output path for embedding matrix (N, D)")
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir).to(device).eval()

    vecs = []
    results = []
    with torch.inference_mode():
        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            inputs = processor(images=img, return_tensors="pt").to(device)
            feat = model.get_image_features(**inputs)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = feat / feat.norm(dim=-1, keepdim=True)
            v = feat[0].cpu().numpy()
            vecs.append(v)
            results.append({
                "file": str(img_path),
                "dim": int(v.shape[0]),
                "norm": round(float(np.linalg.norm(v)), 4),
                "preview": [round(float(x), 5) for x in v[:8]],
            })

    if args.save_npy and vecs:
        np.save(args.save_npy, np.stack(vecs, axis=0))

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
