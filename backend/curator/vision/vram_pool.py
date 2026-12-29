"""VRAM-Resident Vision Pool for Batch Inference on PCIe Gen2 x4 GPUs.

Avoids repeated subprocess creation and multi-gigabyte weight reloads across PCIe Gen2 x4
during batch classification by keeping Pre-Fly (SigLIP-384 + DINOv2-Large + Linear/MLP heads)
and RapidOCR resident in a thread-safe lazy singleton when requested, with explicit unload.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..config import ROOT
from ..workspace import Workspace


class ResidentVisionPool:
    def __init__(self, ws: Workspace, concurrency: Any = None):
        self.ws = ws
        self.concurrency = concurrency
        self._lock = threading.Lock()
        self._prefly_bundle: dict[str, Any] | None = None

    def _resolve_prefly_dir(self) -> Path:
        d = self.ws.p("models", "classification", "prefly")
        if (d / "slop_multiclass_siglip384.pt").is_file():
            return d
        alt = ROOT / "workspace" / "models" / "classification" / "prefly"
        return alt

    def status(self) -> dict[str, Any]:
        return {
            "prefly_resident": self._prefly_bundle is not None,
            "loaded_backbones": list((self._prefly_bundle or {}).get("models", {}).keys()),
        }

    def unload(self) -> dict[str, Any]:
        with self._lock:
            had = self._prefly_bundle is not None
            self._prefly_bundle = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return {"ok": True, "unloaded": had}

    def infer_domain_classifier(self, image_path: Path, device: str = "auto") -> dict[str, Any]:
        """Run resident SigLIP-384 + DINOv2-Large ensemble in-process (~25-35 ms on GPU)."""
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from PIL import Image, ImageOps

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        lease_cm = (
            self.concurrency.gpu.lease(
                owner_kind="vram_pool_domain_classifier",
                vram_mb=3072,
                device=dev if dev.startswith("cuda") else "cuda:0",
                priority=20,
                source="system",
                ttl_sec=120.0,
                timeout_sec=60.0,
            )
            if (self.concurrency is not None and dev.startswith("cuda"))
            else None
        )
        if lease_cm is not None:
            lease_cm.__enter__()
        try:
            return self._infer_domain_classifier_inner(image_path, dev)
        finally:
            if lease_cm is not None:
                lease_cm.__exit__(None, None, None)

    def _infer_domain_classifier_inner(self, image_path: Path, dev: str) -> dict[str, Any]:
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from PIL import Image, ImageOps

        with self._lock:
            if self._prefly_bundle is None or self._prefly_bundle.get("device") != dev:
                mdir = self._resolve_prefly_dir()
                specs = {
                    "siglip384": mdir / "slop_multiclass_siglip384.pt",
                    "dinov2_large": mdir / "slop_multiclass_dinov2_large.pt",
                }
                loaded_models: dict[str, dict[str, Any]] = {}
                classes_ref: list[str] = []
                mode_ref = "multilabel"
                thresholds_ref: list[float] = []

                for mid, ckpt_path in specs.items():
                    if not ckpt_path.is_file():
                        continue
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    classes = list(ckpt["classes"])
                    n_c = len(classes)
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
                        backbone = backbone.to(dev).eval()
                        encode_fn = backbone.encode_image
                    else:
                        import timm
                        backbone = timm.create_model(ckpt["backbone"], pretrained=True, num_classes=0).to(dev).eval()
                        cfg = timm.data.resolve_model_data_config(backbone)
                        transform = timm.data.create_transform(**cfg, is_training=False)
                        encode_fn = backbone

                    loaded_models[mid] = {
                        "encode_fn": encode_fn,
                        "transform": transform,
                        "mu": mu,
                        "sd": sd,
                        "lin": lin,
                        "mlp": mlp,
                        "mode": str(ckpt.get("mode") or "multiclass").lower(),
                    }
                    classes_ref = classes
                    mode_ref = loaded_models[mid]["mode"]
                    thresholds_ref = [float(x) for x in (ckpt.get("thresholds") or [0.5] * n_c)]

                if not loaded_models:
                    raise FileNotFoundError(f"No Pre-Fly checkpoints found in {mdir}")
                self._prefly_bundle = {
                    "device": dev,
                    "models": loaded_models,
                    "classes": classes_ref,
                    "mode": mode_ref,
                    "thresholds": thresholds_ref,
                }

            bundle = self._prefly_bundle

        per_m: dict[str, np.ndarray] = {}
        with Image.open(image_path) as raw_im:
            rgb = ImageOps.exif_transpose(raw_im).convert("RGB")

        for mid, mdata in bundle["models"].items():
            x = mdata["transform"](rgb).unsqueeze(0).to(bundle["device"])
            with torch.inference_mode():
                e = mdata["encode_fn"](x)
                if isinstance(e, (tuple, list)):
                    e = e[0]
                e = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                emb = e.float().cpu().numpy()
                xt = torch.tensor((emb - mdata["mu"]) / mdata["sd"], dtype=torch.float32)
                z1 = mdata["lin"](xt)
                z2 = mdata["mlp"](xt)
                if mdata["mode"] == "multilabel":
                    p = (0.45 * torch.sigmoid(z1) + 0.55 * torch.sigmoid(z2))[0].numpy()
                else:
                    p = (0.45 * F.softmax(z1, dim=-1) + 0.55 * F.softmax(z2, dim=-1))[0].numpy()
                per_m[mid] = p

        if "siglip384" in per_m and "dinov2_large" in per_m:
            comb = 0.55 * per_m["siglip384"] + 0.45 * per_m["dinov2_large"]
        else:
            comb = next(iter(per_m.values()))

        classes = bundle["classes"]
        ranked = sorted(
            [{"category": classes[i], "prob": round(float(comb[i]), 4)} for i in range(len(classes))],
            key=lambda item: item["prob"],
            reverse=True,
        )
        scores_map = {classes[i]: round(float(comb[i]), 4) for i in range(len(classes))}
        per_model_map = {
            mid: {classes[i]: round(float(arr[i]), 4) for i in range(len(classes))}
            for mid, arr in per_m.items()
        }
        return {
            "scores": scores_map,
            "ranked_categories": ranked,
            "per_model": per_model_map,
        }
