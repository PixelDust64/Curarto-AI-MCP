#!/usr/bin/env python3
"""Standalone CLI endpoint for YOLO11x Watermark Detection + Patch-based LaMa Inpainting."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output, resolve_device


def main() -> int:
    ap = base_parser("Detect watermarks/signatures (YOLO11x) and optionally inpaint with LaMa (512x512 patch)")
    ap.add_argument("--yolo-weights", default=str(MODELS_DIR / "detection" / "yolo11x_watermark.pt"))
    ap.add_argument("--lama-onnx", default=str(MODELS_DIR / "inpainting" / "lama" / "inpainting_lama_2025jan.onnx"))
    ap.add_argument("--conf", type=float, default=0.15, help="Watermark detection confidence threshold")
    ap.add_argument("--pad", type=int, default=22, help="Mask dilation padding in pixels around each box")
    ap.add_argument("--detect-only", action="store_true", help="Only detect boxes; skip LaMa inpainting")
    ap.add_argument("--output-dir", default="", help="Directory to save cleaned images (required to write inpainted files)")
    args = ap.parse_args()

    import cv2
    import numpy as np
    import onnxruntime as ort
    from ultralytics import YOLO

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    yolo = YOLO(args.yolo_weights)
    sess = None
    if not args.detect_only:
        # LaMa 2025jan ONNX uses quantized DequantizeLinear nodes supported by CPUExecutionProvider
        sess = ort.InferenceSession(args.lama_onnx, providers=["CPUExecutionProvider"])

    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for img_path in images:
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        preds = yolo.predict(str(img_path), conf=args.conf, device=device, verbose=False)[0]

        mask = np.zeros((h, w), dtype=np.uint8)
        boxes = []
        for b in preds.boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
            bconf = round(float(b.conf[0]), 4)
            boxes.append({"label": "watermark", "conf": bconf, "xyxy": [x1, y1, x2, y2]})
            mx1, my1 = max(0, x1 - args.pad), max(0, y1 - args.pad)
            mx2, my2 = min(w, x2 + args.pad), min(h, y2 + args.pad)
            mask[my1:my2, mx1:mx2] = 255

        saved_path = None
        if sess is not None and boxes and out_dir is not None:
            clean = img_bgr.copy()
            num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            for lbl in range(1, num_labels):
                bx, by, bw, bh, _ = stats[lbl]
                cx, cy = bx + bw // 2, by + bh // 2
                side = max(512, max(bw, bh) + 128)
                px1 = max(0, min(w - side, cx - side // 2))
                py1 = max(0, min(h - side, cy - side // 2))
                px2 = min(w, px1 + side)
                py2 = min(h, py1 + side)

                patch_img = clean[py1:py2, px1:px2]
                patch_msk = mask[py1:py2, px1:px2]
                ph, pw = patch_img.shape[:2]

                inp_img = cv2.resize(patch_img, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                inp_img = np.transpose(inp_img[:, :, ::-1], (2, 0, 1))[None, ...]
                inp_msk = cv2.resize(patch_msk, (512, 512), interpolation=cv2.INTER_NEAREST)
                inp_msk = (inp_msk > 0).astype(np.float32)[None, None, ...]

                out = sess.run(None, {"image": inp_img, "mask": inp_msk})[0][0]
                out_rgb = np.clip(np.transpose(out, (1, 2, 0)), 0, 255).astype(np.uint8)
                out_bgr = cv2.resize(out_rgb[:, :, ::-1], (pw, ph), interpolation=cv2.INTER_CUBIC)

                m_bool = patch_msk > 0
                patch_out = clean[py1:py2, px1:px2]
                patch_out[m_bool] = out_bgr[m_bool]

            dst = out_dir / f"{img_path.stem}_cleaned{img_path.suffix}"
            cv2.imwrite(str(dst), clean)
            saved_path = str(dst)

        results.append({
            "file": str(img_path),
            "width": w,
            "height": h,
            "watermarks": boxes,
            "cleaned_path": saved_path,
        })

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
