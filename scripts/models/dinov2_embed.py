#!/usr/bin/env python3
"""Standalone CLI endpoint for DINOv2-Large structural visual embeddings (1024d)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, collect_images, emit_output, resolve_device


def main() -> int:
    ap = base_parser("Extract L2-normalized DINOv2-Large embeddings (1024d) from image(s)")
    ap.add_argument("--backbone", default="vit_large_patch14_dinov2.lvd142m")
    ap.add_argument("--save-npy", default="", help="Optional .npy output path for embedding matrix (N, 1024)")
    args = ap.parse_args()

    import numpy as np
    import timm
    import torch
    from PIL import Image
    from timm.data import create_transform, resolve_data_config

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    model = timm.create_model(args.backbone, pretrained=True, num_classes=0).to(device).eval()
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model), is_training=False)

    vecs = []
    results = []
    with torch.inference_mode():
        for img_path in images:
            tensor = transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            feat = model(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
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
