#!/usr/bin/env python3
"""Standalone CLI endpoint for SAM-HQ segmentation (sam_hq_vit_h.pth)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output, resolve_device


def main() -> int:
    ap = base_parser("Run SAM-HQ segmentation on image(s)")
    ap.add_argument("--checkpoint", default=str(MODELS_DIR / "segmentation" / "sam_hq_vit_h.pth"))
    ap.add_argument("--model-type", default="vit_h", choices=["vit_h", "vit_l", "vit_b", "vit_tiny"])
    ap.add_argument("--box", default="", help="Bounding box prompt x1,y1,x2,y2")
    ap.add_argument("--point", default="", help="Point prompt x,y (defaults to image center if no box/point)")
    ap.add_argument("--save-mask", default="", help="Optional directory to save binary PNG mask(s)")
    args = ap.parse_args()

    import numpy as np
    from PIL import Image
    from segment_anything_hq import SamPredictor, sam_model_registry

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint).to(device)
    predictor = SamPredictor(sam)
    mask_dir = Path(args.save_mask) if args.save_mask else None
    if mask_dir:
        mask_dir.mkdir(parents=True, exist_ok=True)

    box_arr = np.array([float(v) for v in args.box.split(",")], dtype=np.float32) if args.box else None
    pt_arr = np.array([[float(v) for v in args.point.split(",")]], dtype=np.float32) if args.point else None

    results = []
    for img_path in images:
        rgb = np.asarray(Image.open(img_path).convert("RGB"))
        predictor.set_image(rgb)
        if box_arr is not None:
            masks, scores, _ = predictor.predict(box=box_arr, multimask_output=False)
        else:
            pts = pt_arr if pt_arr is not None else np.array([[rgb.shape[1] / 2, rgb.shape[0] / 2]], dtype=np.float32)
            masks, scores, _ = predictor.predict(point_coords=pts, point_labels=np.array([1]), multimask_output=False)

        best_mask = masks[0]
        mask_out = None
        if mask_dir:
            mask_out = str(mask_dir / f"{img_path.stem}_mask.png")
            Image.fromarray((best_mask * 255).astype(np.uint8)).save(mask_out)

        results.append({
            "file": str(img_path),
            "score": round(float(scores[0]), 4),
            "mask_area_px": int(best_mask.sum()),
            "mask_shape": list(best_mask.shape),
            "saved_mask": mask_out,
        })

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
