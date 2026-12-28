#!/usr/bin/env python3
"""Standalone CLI endpoint for JTP-3 / JTP_PILOT2 tagger."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output, resolve_device


def main() -> int:
    ap = base_parser("Run JTP_PILOT2 (JTP-3) tagger on image(s)")
    ap.add_argument("--model-dir", default=str(MODELS_DIR / "tagging" / "jtp-3" / "JTP_PILOT2"))
    ap.add_argument("-t", "--threshold", type=float, default=0.20, help="Tag confidence threshold")
    ap.add_argument("--write-txt", action="store_true", help="Write .txt sidecar next to each image")
    args = ap.parse_args()

    import safetensors.torch
    import timm
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    from torchvision.transforms import InterpolationMode

    model_dir = Path(args.model_dir)
    weights = model_dir / "JTP_PILOT2-e3-vit_so400m_patch14_siglip_384.safetensors"
    tags_path = model_dir / "tags.json"

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    raw_tags = json.loads(tags_path.read_text(encoding="utf-8"))
    allowed_tags = [k.replace("_", " ") for k in raw_tags.keys()]
    num_classes = len(allowed_tags)

    class GatedHead(torch.nn.Module):
        def __init__(self, num_features: int, n_cls: int):
            super().__init__()
            self.num_classes = n_cls
            self.linear = torch.nn.Linear(num_features, n_cls * 2)
            self.act = torch.nn.Sigmoid()
            self.gate = torch.nn.Sigmoid()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.linear(x)
            return self.act(x[:, : self.num_classes]) * self.gate(x[:, self.num_classes :])

    model = timm.create_model(
        "vit_so400m_patch14_siglip_384.webli",
        pretrained=False,
        num_classes=num_classes,
    )
    model.head = GatedHead(min(model.head.weight.shape), num_classes)
    safetensors.torch.load_model(model, str(weights))
    model = model.to(device).eval()

    results = []
    with torch.inference_mode():
        for img_path in images:
            img = Image.open(img_path).convert("RGBA")
            bg = Image.new("RGBA", img.size, (128, 128, 128, 255))
            img = Image.alpha_composite(bg, img).convert("RGB")
            w, h = img.size
            scale = min(384 / h, 384 / w)
            nh, nw = min(round(h * scale), 384), min(round(w * scale), 384)
            img = TF.resize(img, (nh, nw), InterpolationMode.LANCZOS)
            hp, wp = 384 - nh, 384 - nw
            img = TF.pad(img, (wp // 2, hp // 2, wp - wp // 2, hp - hp // 2), 128)
            tensor = TF.normalize(TF.to_tensor(img), [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]).unsqueeze(0).to(device)

            probs = model(tensor)[0].float().cpu()
            matched = [
                (allowed_tags[i], round(float(probs[i]), 4))
                for i in range(len(probs))
                if float(probs[i]) >= args.threshold
            ]
            matched.sort(key=lambda x: x[1], reverse=True)
            tag_str = ", ".join(t for t, _ in matched)
            if args.write_txt:
                img_path.with_suffix(".txt").write_text(tag_str, encoding="utf-8")
            results.append({"file": str(img_path), "tags": tag_str, "scores": dict(matched[:30])})

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
