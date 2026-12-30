#!/usr/bin/env python3
"""Standalone CLI endpoint for AMD FidelityFX Super Resolution 1.0 (FSR CAS via Wine/CLI)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, base_parser, collect_images, emit_output

sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    ap = base_parser("Upscale image(s) using Vulkan+libplacebo FSR, AMD CAS CPU, or FSR 1.0 CLI")
    ap.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "fsr-vulkan-placebo", "fsr-cas-cpu", "fsr-1.0", "lanczos", "bicubic"],
        help="Upscaler engine (default: auto -> fsr-vulkan-placebo if available, else fsr-cas-cpu)",
    )
    ap.add_argument("--scale", type=float, default=2.0, help="Scale factor (2, 3, 4)")
    ap.add_argument("--resize-x", type=int, default=None, help="Explicit target width")
    ap.add_argument("--resize-y", type=int, default=None, help="Explicit target height")
    ap.add_argument("--sharpness", type=float, default=1.0, help="CAS sharpness [0.0..1.0]")
    ap.add_argument("--color-boost", action="store_true", help="Apply subtle Color(1.05) + Contrast(1.02) boost")
    ap.add_argument("--output-dir", default="", help="Output directory (defaults to workspace/sandbox/upscaled)")
    args = ap.parse_args()

    from curator.config import Settings
    from curator.vision.upscaler import UpscalerService
    from curator.workspace import Workspace

    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    ws = Workspace(Settings())
    svc = UpscalerService(ws)
    out_dir = Path(args.output_dir) if args.output_dir else None

    results = []
    for img_path in images:
        res = svc.upscale_image(
            img_path,
            engine=args.engine,
            scale=args.scale,
            resize_x=args.resize_x,
            resize_y=args.resize_y,
            sharpness=args.sharpness,
            color_boost=args.color_boost,
            output_dir=out_dir,
        )
        results.append(res)

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
