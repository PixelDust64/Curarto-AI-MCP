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
    ap.add_argument("--lama-torchscript", default=str(MODELS_DIR / "inpainting" / "lama" / "big-lama.pt"))
    ap.add_argument("--conf", type=float, default=0.15, help="Watermark detection confidence threshold")
    ap.add_argument("--pad", type=int, default=22, help="Mask dilation padding in pixels around each box")
    ap.add_argument("--detect-only", action="store_true", help="Only detect boxes; skip LaMa inpainting")
    ap.add_argument("--batch-size", type=int, default=32, help="YOLO11x detection batch size")
    ap.add_argument("--lama-workers", type=int, default=4, help="Parallel CPU workers for LaMa inpainting")
    ap.add_argument("--output-dir", default="", help="Directory to save cleaned images (required to write inpainted files)")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor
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
    lama_gpu_model = None
    lama_backend = "none"
    lama_fallback_reason = ""
    sess = None
    if not args.detect_only:
        import torch

        ts_path = Path(args.lama_torchscript)
        if device != "cpu" and torch.cuda.is_available() and ts_path.is_file():
            try:
                lama_gpu_model = torch.jit.load(str(ts_path), map_location=device).eval()
                lama_backend = "cuda_torchscript"
            except Exception as exc:
                lama_gpu_model = None
                lama_fallback_reason = f"big-lama.pt CUDA load failed: {exc}"
        elif device != "cpu" and not ts_path.is_file():
            lama_fallback_reason = f"big-lama.pt not found at {ts_path}; using CPU ONNX fallback"

        if lama_gpu_model is None:
            # Automatic CPU fallback: LaMa 2025jan ONNX quantized DequantizeLinear runs on CPUExecutionProvider
            sess = ort.InferenceSession(args.lama_onnx, providers=["CPUExecutionProvider"])
            lama_backend = "cpu_onnx"

    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    bs = max(1, int(args.batch_size))
    n_lama_workers = max(1, int(args.lama_workers))
    # Pre-create per-worker ONNX sessions only when using CPU ONNX fallback
    sessions: list[Any] = []
    if sess is not None:
        sessions.append(sess)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        for _ in range(n_lama_workers - 1):
            sessions.append(ort.InferenceSession(args.lama_onnx, sess_options=so, providers=["CPUExecutionProvider"]))

    def _run_lama_patch(worker_idx: int, inp_img: Any, inp_msk: Any) -> Any:
        if lama_gpu_model is not None:
            import torch

            with torch.inference_mode():
                t_img = torch.from_numpy(np.ascontiguousarray(inp_img)).to(device)
                t_msk = torch.from_numpy(np.ascontiguousarray(inp_msk)).to(device)
                out_t = lama_gpu_model(t_img, t_msk)[0]
                out_np = out_t.detach().float().cpu().numpy()
                # big-lama.pt outputs [0, 1] or [0, 255] depending on export; normalize safely
                if float(out_np.max()) <= 1.5:
                    out_np = out_np * 255.0
                return out_np
        local_sess = sessions[worker_idx % len(sessions)]
        return local_sess.run(None, {"image": inp_img, "mask": inp_msk})[0][0]

    def _inpaint_one(worker_idx: int, img_path: Path, boxes: list[dict[str, Any]]) -> tuple[int, int, str | None]:
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return 0, 0, None
        h, w = img_bgr.shape[:2]
        if not boxes or (lama_gpu_model is None and not sessions) or out_dir is None:
            return w, h, None

        mask = np.zeros((h, w), dtype=np.uint8)
        for b in boxes:
            x1, y1, x2, y2 = b["xyxy"]
            mx1, my1 = max(0, x1 - args.pad), max(0, y1 - args.pad)
            mx2, my2 = min(w, x2 + args.pad), min(h, y2 + args.pad)
            mask[my1:my2, mx1:mx2] = 255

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

            out = _run_lama_patch(worker_idx, inp_img, inp_msk)
            out_rgb = np.clip(np.transpose(out, (1, 2, 0)), 0, 255).astype(np.uint8)
            out_bgr = cv2.resize(out_rgb[:, :, ::-1], (pw, ph), interpolation=cv2.INTER_CUBIC)

            m_bool = patch_msk > 0
            patch_out = clean[py1:py2, px1:px2]
            patch_out[m_bool] = out_bgr[m_bool]

        dst = out_dir / f"{img_path.stem}_cleaned{img_path.suffix}"
        if dst.suffix.lower() == ".png":
            cv2.imwrite(str(dst), clean, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        else:
            cv2.imwrite(str(dst), clean)
        return w, h, str(dst)

    # 1. Batched YOLO11x GPU detection
    detected_records: list[tuple[Path, int, int, list[dict[str, Any]]]] = []
    for start in range(0, len(images), bs):
        chunk = images[start : start + bs]
        preds_list = yolo.predict([str(p) for p in chunk], conf=args.conf, device=device, batch=len(chunk), verbose=False)
        for img_path, preds in zip(chunk, preds_list):
            h, w = preds.orig_shape[:2]
            boxes = []
            for b in preds.boxes:
                x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                bconf = round(float(b.conf[0]), 4)
                boxes.append({"label": "watermark", "conf": bconf, "xyxy": [x1, y1, x2, y2]})
            detected_records.append((img_path, int(w), int(h), boxes))

    # 2. LaMa Inpainting ONLY on images with detected watermarks (GPU sequential or CPU multi-worker)
    results = []
    has_lama = (lama_gpu_model is not None) or bool(sessions)
    to_inpaint = [(idx, rec[0], rec[3]) for idx, rec in enumerate(detected_records) if rec[3] and has_lama and out_dir]
    inpainted_map: dict[int, str | None] = {}
    if to_inpaint:
        eff_workers = 1 if lama_gpu_model is not None else n_lama_workers
        if eff_workers == 1:
            for idx, p, b in to_inpaint:
                _, _, saved_path = _inpaint_one(0, p, b)
                inpainted_map[idx] = saved_path
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                futs = {
                    pool.submit(_inpaint_one, w_i, p, b): idx
                    for w_i, (idx, p, b) in enumerate(to_inpaint)
                }
                for f, idx in futs.items():
                    _, _, saved_path = f.result()
                    inpainted_map[idx] = saved_path

    for idx, (img_path, w, h, boxes) in enumerate(detected_records):
        results.append({
            "file": str(img_path),
            "width": w,
            "height": h,
            "watermarks": boxes,
            "cleaned_path": inpainted_map.get(idx),
            "lama_backend": lama_backend,
            "lama_fallback_reason": lama_fallback_reason,
        })

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
