#!/usr/bin/env python3
"""Standalone CLI endpoint for Pre-Fly Domain & Content Classifier (SigLIP-384 + DINOv2-Large)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, ROOT, base_parser, collect_images, emit_output, resolve_device

sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    ap = base_parser("Run Pre-Fly Domain & Content Classifier (SigLIP-384 + DINOv2-Large) on image(s)")
    ap.add_argument("--models", nargs="+", default=["siglip384", "dinov2_large"], choices=["siglip384", "dinov2_large"])
    ap.add_argument("--model-dir", default=str(MODELS_DIR / "classification" / "prefly"))
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image, ImageOps

    device = resolve_device(args.device)
    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    model_dir = Path(args.model_dir)
    spec_files = {
        "siglip384": model_dir / "slop_multiclass_siglip384.pt",
        "dinov2_large": model_dir / "slop_multiclass_dinov2_large.pt",
    }

    per_model_probs: dict[str, np.ndarray] = {}
    classes_ref: list[str] = []
    thresholds_ref: list[float] = []
    mode_ref = "multilabel"

    for mid in args.models:
        ckpt_path = spec_files[mid]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        classes = list(ckpt["classes"])
        n_c = len(classes)
        mode = str(ckpt.get("mode") or "multiclass").lower()
        mu, sd = ckpt["mu"], ckpt["sd"]
        in_dim = int(mu.shape[1])

        lin = nn.Linear(in_dim, n_c)
        lin.load_state_dict(ckpt["linear_state"])
        lin.eval()

        mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, n_c),
        )
        mlp.load_state_dict(ckpt["mlp_state"])
        mlp.eval()

        if mid == "siglip384":
            import open_clip
            backbone, _, transform = open_clip.create_model_and_transforms(
                ckpt["backbone"], pretrained=ckpt.get("pretrained", "webli")
            )
            backbone = backbone.to(device).eval()
            encode_fn = backbone.encode_image
        else:
            import timm
            backbone = timm.create_model(ckpt["backbone"], pretrained=True, num_classes=0).to(device).eval()
            cfg = timm.data.resolve_model_data_config(backbone)
            transform = timm.data.create_transform(**cfg, is_training=False)
            encode_fn = backbone

        embs = []
        with torch.inference_mode():
            for p in images:
                with Image.open(p) as im:
                    tensor = transform(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0).to(device)
                feats = encode_fn(tensor)
                if isinstance(feats, (tuple, list)):
                    feats = feats[0]
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                embs.append(feats.float().cpu().numpy())

        del backbone
        if device == "cuda":
            torch.cuda.empty_cache()

        E = np.vstack(embs)
        X_t = torch.tensor((E - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            z1 = lin(X_t)
            z2 = mlp(X_t)
            if mode == "multilabel":
                p_lin = torch.sigmoid(z1).numpy()
                p_mlp = torch.sigmoid(z2).numpy()
            else:
                p_lin = F.softmax(z1, dim=-1).numpy()
                p_mlp = F.softmax(z2, dim=-1).numpy()

        per_model_probs[mid] = 0.45 * p_lin + 0.55 * p_mlp
        classes_ref = classes
        mode_ref = mode
        thresholds_ref = [float(t) for t in (ckpt.get("thresholds") or [0.5] * n_c)]

    if len(per_model_probs) == 2:
        comb = 0.55 * per_model_probs["siglip384"] + 0.45 * per_model_probs["dinov2_large"]
    else:
        comb = next(iter(per_model_probs.values()))

    results = []
    for idx, img_path in enumerate(images):
        row_p = comb[idx]
        ranked = sorted(
            [{"category": classes_ref[c], "prob": round(float(row_p[c]), 4)} for c in range(len(classes_ref))],
            key=lambda x: x["prob"],
            reverse=True,
        )
        active = [
            classes_ref[c]
            for c in range(len(classes_ref))
            if (float(row_p[c]) >= thresholds_ref[c] if mode_ref == "multilabel" else c == int(row_p.argmax()))
        ] or [ranked[0]["category"]]
        results.append({
            "file": str(img_path),
            "predicted_category": ranked[0]["category"],
            "active_labels": active,
            "is_art": "Realartworks" in active,
            "ranked_categories": ranked[:4],
        })

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
