#!/usr/bin/env python3
"""Standalone CLI endpoint for WD-v3 EVA02-Large ONNX tagger."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output


def main() -> int:
    ap = base_parser("Run WD-v3 ONNX tagger on image(s)")
    ap.add_argument("--model-dir", default=str(MODELS_DIR / "tagging" / "wd-v3-onnx"))
    ap.add_argument("-t", "--threshold", type=float, default=0.35, help="General/character tag threshold")
    ap.add_argument("--batch-size", type=int, default=32, help="GPU/CPU inference batch size")
    ap.add_argument("--decode-workers", type=int, default=4, help="CPU threads for parallel image decode/resize")
    ap.add_argument("--write-txt", action="store_true", help="Write .txt sidecar next to each image")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    model_dir = Path(args.model_dir)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    tags: list[tuple[str, int]] = []
    with open(model_dir / "selected_tags.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tags.append((row["name"].replace("_", " "), int(row["category"])))

    if args.device != "cpu" and callable(getattr(ort, "preload_dlls", None)):
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:
            pass
    providers = ["CPUExecutionProvider"] if args.device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        sess = ort.InferenceSession(str(model_dir / "model.onnx"), providers=providers)
    except Exception:
        sess = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])

    input_name = sess.get_inputs()[0].name
    size = int(sess.get_inputs()[0].shape[1] or 448)
    bs = max(1, int(args.batch_size))
    decode_workers = max(1, int(args.decode_workers))

    def _prep(img_path: Path) -> tuple[Path, Any]:
        with Image.open(img_path) as im:
            img = im.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, img).convert("RGB")
        max_dim = max(rgb.size)
        pad_img = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        pad_img.paste(rgb, ((max_dim - rgb.width) // 2, (max_dim - rgb.height) // 2))
        if max_dim != size:
            pad_img = pad_img.resize((size, size), Image.BICUBIC)
        arr = np.asarray(pad_img, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
        return img_path, arr

    results = []
    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for start in range(0, len(images), bs):
            chunk = images[start : start + bs]
            prepped = list(pool.map(_prep, chunk))
            batch_arr = np.stack([arr for _, arr in prepped], axis=0)
            batch_preds = sess.run(None, {input_name: batch_arr})[0]

            for (img_path, _), preds in zip(prepped, batch_preds):
                ratings = {tags[i][0]: round(float(preds[i]), 4) for i in range(len(tags)) if tags[i][1] == 9}
                selected = [
                    (tags[i][0], round(float(preds[i]), 4))
                    for i in range(len(tags))
                    if tags[i][1] in (0, 4) and float(preds[i]) >= args.threshold
                ]
                selected.sort(key=lambda x: x[1], reverse=True)
                tag_str = ", ".join(t for t, _ in selected)
                if args.write_txt:
                    img_path.with_suffix(".txt").write_text(tag_str, encoding="utf-8")
                results.append({"file": str(img_path), "rating": ratings, "tags": tag_str})

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
