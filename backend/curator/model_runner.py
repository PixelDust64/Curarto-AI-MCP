"""Unified Vision Model & VLM Runner + Self-Test Engine.

Bridges standalone CLI scripts (`scripts/models/*.py`), REST endpoints (`/api/models/...`),
headless CLI (`python -m curator model ...`), and the CuratorAI MCP server so every
vision model and VLM provider can be inspected, invoked, and tested by agents.
"""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw

from .config import ROOT
from .db import Database
from .models_providers import ExternalProviderManager
from .workspace import Workspace

CALLABLE_MODELS: list[dict[str, Any]] = [
    {
        "id": "domain-classifier",
        "script": "scripts/models/prefly_classify.py",
        "weights_rel": "models/classification/prefly/slop_multiclass_siglip384.pt",
        "category": "classification",
        "output_type": "multilabel_ranked_categories",
        "description": "Pre-Fly ensemble (SigLIP-384 + DINOv2-Large) separating artwork from social-media slop.",
    },
    {
        "id": "aesthetic-quality",
        "script": "scripts/models/aesthetic_scorer.py",
        "weights_rel": "models/classification/aesthetic-scorer/pytorch_model.bin",
        "category": "classification",
        "output_type": "aesthetic_probabilities",
        "description": "Aesthetic & visual quality scorer (cafeai/cafe_aesthetic).",
    },
    {
        "id": "redrocket-hydra-3.5",
        "script": "scripts/models/hydra_tagger.py",
        "weights_rel": "models/tagging/hydra-3.5/models/hydra-3.5.safetensors",
        "category": "tagging",
        "output_type": "tags_and_scores",
        "description": "RedRocket Hydra 3.5 multi-head vision tagger (8,886 tags).",
    },
    {
        "id": "jtp-3",
        "script": "scripts/models/jtp3_tagger.py",
        "weights_rel": "models/tagging/jtp-3/JTP_PILOT2/JTP_PILOT2-e3-vit_so400m_patch14_siglip_384.safetensors",
        "category": "tagging",
        "output_type": "tags_and_scores",
        "description": "Joint Tagger Project (JTP_PILOT2 ViT-SO400M SigLIP-384) illustration/furry tagger.",
    },
    {
        "id": "wd-v3-onnx",
        "script": "scripts/models/wd_v3_tagger.py",
        "weights_rel": "models/tagging/wd-v3-onnx/model.onnx",
        "category": "tagging",
        "output_type": "tags_and_ratings",
        "description": "SmilingWolf WD-v3 EVA02-Large ONNX anime & general tagger.",
    },
    {
        "id": "yolo-v11-bbox",
        "script": "scripts/models/yolo_detect.py",
        "weights_rel": "models/detection/yolo11m.pt",
        "category": "detection_bbox",
        "output_type": "bounding_boxes",
        "description": "YOLOv11m general object and person bounding-box detector.",
    },
    {
        "id": "yolo-character-face",
        "script": "scripts/models/yolo_face_detect.py",
        "weights_rel": "models/detection/character-face.pt",
        "category": "detection_bbox",
        "output_type": "bounding_boxes",
        "description": "Character and face bounding-box detector (face_yolov8m).",
    },
    {
        "id": "yolo11x-watermark",
        "script": "scripts/models/watermark_inpaint.py",
        "default_args": ["--detect-only"],
        "weights_rel": "models/detection/yolo11x_watermark.pt",
        "category": "detection_bbox",
        "output_type": "bounding_boxes",
        "description": "YOLO11x watermark, Patreon header, and artist signature detector.",
    },
    {
        "id": "lama-inpainting",
        "script": "scripts/models/watermark_inpaint.py",
        "weights_rel": "models/inpainting/lama/inpainting_lama_2025jan.onnx",
        "category": "inpainting",
        "output_type": "inpainted_image",
        "description": "Patch-based 512x512 LaMa ONNX watermark and signature remover.",
    },
    {
        "id": "fsr-upscale",
        "script": "scripts/models/fsr_upscale.py",
        "weights_rel": "tools/sd-webui-fsr-integration-for-neo/FidelityFX-CLI/FidelityFX_CLI.exe",
        "category": "upscale",
        "output_type": "upscaled_image",
        "description": "AMD FidelityFX Super Resolution 1.0 (CAS) upscaler (requires Wine on Linux).",
    },
    {
        "id": "sam-hq",
        "script": "scripts/models/sam_hq_segment.py",
        "weights_rel": "models/segmentation/sam_hq_vit_h.pth",
        "category": "segmentation",
        "output_type": "segmentation_mask",
        "description": "SAM-HQ (ViT-H) high-quality instance mask predictor from box or point prompts.",
    },
    {
        "id": "mediapipe-landmarks",
        "script": "scripts/models/mediapipe_landmarks.py",
        "weights_rel": "models/segmentation/mediapipe/face_landmarker.task",
        "category": "segmentation",
        "output_type": "landmarks",
        "description": "MediaPipe face and pose landmark detector.",
    },
    {
        "id": "siglip2-embeddings",
        "script": "scripts/models/siglip2_embed.py",
        "weights_rel": "models/embeddings/siglip2/model.safetensors",
        "category": "embeddings_ocr",
        "output_type": "embedding_vector_768d",
        "description": "L2-normalized SigLIP2 semantic visual embeddings (768d).",
    },
    {
        "id": "dinov2-embeddings",
        "script": "scripts/models/dinov2_embed.py",
        "weights_rel": "",
        "category": "embeddings_ocr",
        "output_type": "embedding_vector_1024d",
        "description": "L2-normalized DINOv2-Large structural visual embeddings (1024d).",
    },
    {
        "id": "rapidocr",
        "script": "scripts/models/rapidocr_detect.py",
        "weights_rel": "models/ocr/rapidocr/PP-OCRv6_det_small.onnx",
        "category": "embeddings_ocr",
        "output_type": "ocr_polygons_and_text",
        "description": "RapidOCR (PP-OCRv6 ONNX) text polygon detection and recognition.",
    },
    {
        "id": "vlm-provider",
        "script": "scripts/models/vlm_infer.py",
        "weights_rel": "config/external_providers.yaml",
        "category": "vlm",
        "output_type": "vlm_response",
        "description": "Configured external/local VLM provider (LM Studio / BeaverAI / OpenAI-compatible).",
    },
    {
        "id": "random-forest-classifier",
        "script": "scripts/models/classical_rf.py",
        "weights_rel": "models/classification/random-forest/model.joblib",
        "category": "classification",
        "output_type": "ranked_categories",
        "description": "CPU Random Forest classifier (scikit-learn) over visual & geometry features.",
    },
    {
        "id": "knn-embedding-classifier",
        "script": "scripts/models/classical_knn.py",
        "weights_rel": "models/classification/knn/model.joblib",
        "category": "classification",
        "output_type": "ranked_categories",
        "description": "CPU K-Nearest Neighbors classifier (scikit-learn) over visual & geometry features.",
    },
    {
        "id": "isolation-forest-anomaly",
        "script": "scripts/models/classical_iforest.py",
        "weights_rel": "models/classification/isolation-forest/model.joblib",
        "category": "classification",
        "output_type": "anomaly_scores",
        "description": "Unsupervised Isolation Forest outlier/anomaly detector (scikit-learn CPU).",
    },
    {
        "id": "phash-perceptual-hash",
        "script": "scripts/models/phash_hasher.py",
        "weights_rel": "",
        "category": "embeddings_ocr",
        "output_type": "perceptual_hashes",
        "description": "64-bit perceptual hashing (pHash/dHash) & near-duplicate clustering (CPU).",
    },
]


class VisionModelRunner:
    def __init__(
        self,
        ws: Workspace,
        db: Database,
        providers: ExternalProviderManager,
        concurrency: Any = None,
    ):
        self.ws = ws
        self.db = db
        self.providers = providers
        self.concurrency = concurrency
        self._by_id = {m["id"]: m for m in CALLABLE_MODELS}

    def list_models(self) -> list[dict[str, Any]]:
        out = []
        for m in CALLABLE_MODELS:
            script_abs = ROOT / m["script"]
            if m["weights_rel"]:
                w_path = self.ws.p(*m["weights_rel"].split("/"))
                # Fallback to repo workspace/models when testing with a temp workspace
                if not w_path.exists():
                    alt = ROOT / "workspace" / m["weights_rel"]
                    if alt.exists():
                        w_path = alt
                weights_ok = w_path.exists()
            else:
                weights_ok = True
            out.append({
                **m,
                "script_exists": script_abs.is_file(),
                "weights_ready": weights_ok,
                "ready": script_abs.is_file() and weights_ok,
            })
        return out

    def resolve_target_path(self, *, asset_id: int | None = None, path: str | None = None) -> Path:
        if asset_id is not None:
            row = self.db.one("SELECT path FROM assets WHERE id=?", (int(asset_id),))
            if not row:
                raise FileNotFoundError(f"Asset {asset_id} not found in database.")
            p = Path(str(row["path"]))
            if not p.exists():
                raise FileNotFoundError(f"Asset {asset_id} file missing on disk: {p}")
            return p
        if path:
            p = Path(path).expanduser()
            if not p.is_absolute():
                p = (ROOT / p).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Path not found: {p}")
            return p
        raise ValueError("Provide either asset_id or path.")

    def invoke(
        self,
        model_id: str,
        *,
        asset_id: int | None = None,
        path: str | None = None,
        device: str = "auto",
        limit: int = 0,
        recursive: bool = False,
        extra_args: list[str] | None = None,
        timeout: int = 180,
    ) -> dict[str, Any]:
        spec = self._by_id.get(model_id)
        if not spec:
            raise KeyError(f"Unknown callable model '{model_id}'. Valid IDs: {sorted(self._by_id)}")

        target = self.resolve_target_path(asset_id=asset_id, path=path)
        script_abs = ROOT / spec["script"]
        if not script_abs.is_file():
            raise FileNotFoundError(f"Script missing: {script_abs}")

        cmd = [sys.executable, str(script_abs), str(target), "--json", "--device", device]
        if recursive:
            cmd.append("--recursive")
        if limit > 0:
            cmd.extend(["--limit", str(int(limit))])
        for d_arg in spec.get("default_args") or []:
            if not extra_args or d_arg not in extra_args:
                cmd.append(d_arg)
        if model_id == "lama-inpainting" and (not extra_args or "--output-dir" not in extra_args):
            out_dir = self.ws.p("sandbox", "lama_cli_out")
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--output-dir", str(out_dir)])
        if extra_args:
            cmd.extend(str(a) for a in extra_args)

        t0 = time.perf_counter()
        env = {**os.environ, "MPLCONFIGDIR": "/tmp/matplotlib-curator", "YOLO_CONFIG_DIR": "/tmp/ultralytics-curator"}
        uses_gpu = (device != "cpu") and (
            model_id
            not in (
                "rapidocr",
                "mediapipe-landmarks",
                "fsr-upscale",
                "random-forest-classifier",
                "knn-embedding-classifier",
                "isolation-forest-anomaly",
                "phash-perceptual-hash",
            )
        )
        if self.concurrency is not None and uses_gpu:
            with self.concurrency.gpu.lease(
                owner_kind=f"model:{model_id}",
                vram_mb=3072,
                device=device if device.startswith("cuda") else "cuda:0",
                priority=30,
                source="api",
                ttl_sec=max(60.0, float(timeout)),
                timeout_sec=min(60.0, float(timeout)),
            ):
                proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env, timeout=timeout)
        else:
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env, timeout=timeout)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if proc.returncode != 0:
            return {
                "ok": False,
                "model_id": model_id,
                "latency_ms": latency_ms,
                "error": (proc.stderr or proc.stdout).strip()[-600:],
            }

        stdout = proc.stdout.strip()
        parsed: Any = stdout
        # Extract JSON array or object even if libraries printed info banners before it
        idx = stdout.find("[")
        if idx != -1:
            try:
                parsed = json.loads(stdout[idx:])
            except Exception:
                pass
        return {
            "ok": True,
            "model_id": model_id,
            "target": str(target),
            "latency_ms": latency_ms,
            "results": parsed,
        }

    def infer_vlm_provider(
        self,
        *,
        provider_id: str | None = None,
        prompt: str,
        asset_id: int | None = None,
        path: str | None = None,
        model_override: str | None = None,
        max_tokens: int = 600,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        raw_items = self.providers._load()
        enabled = [p for p in raw_items if p.get("enabled", True)]
        if provider_id:
            target = next((p for p in raw_items if p.get("id") == provider_id), None)
            if not target:
                raise KeyError(f"Provider '{provider_id}' not found")
        else:
            # Prefer local provider first, then cloud
            local_first = sorted(enabled, key=lambda p: 0 if p.get("location") in ("local", "lan") else 1)
            if not local_first:
                raise ValueError("No enabled VLM providers configured.")
            target = local_first[0]

        base_url = str(target.get("base_url") or "").rstrip("/")
        model_id = (model_override or "").strip() or str(target.get("model_id") or "local-model")
        api_key = str(target.get("api_key") or "").strip()

        content: Any = prompt
        resolved_img: str | None = None
        if asset_id is not None or path:
            img_p = self.resolve_target_path(asset_id=asset_id, path=path)
            resolved_img = str(img_p)
            im = Image.open(img_p).convert("RGB")
            im.thumbnail((768, 768))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.perf_counter()
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": content}],
                    "reasoning_effort": "none",
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                },
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code >= 400:
            return {
                "ok": False,
                "provider_id": target.get("id"),
                "provider_name": target.get("name"),
                "status_code": resp.status_code,
                "latency_ms": latency_ms,
                "error": resp.text[:300],
            }
        body = resp.json()
        msg = ((body.get("choices") or [{}])[0].get("message") or {})
        text = str(msg.get("content") or "").strip() or str(msg.get("reasoning_content") or "").strip()
        return {
            "ok": True,
            "provider_id": target.get("id"),
            "provider_name": target.get("name"),
            "model": body.get("model") or model_id,
            "image": resolved_img,
            "latency_ms": latency_ms,
            "response": text,
        }

    def selftest(
        self,
        *,
        mode: str = "check",  # "check" (--help + weights) | "infer" (live inference on synthetic image)
        model_ids: list[str] | None = None,
        device: str = "auto",
    ) -> dict[str, Any]:
        catalog = self.list_models()
        if model_ids:
            wanted = set(model_ids)
            catalog = [m for m in catalog if m["id"] in wanted]

        report_items = []
        with tempfile.TemporaryDirectory() as td:
            sample_img = Path(td) / "selftest_sample.png"
            im = Image.new("RGB", (384, 384), (245, 245, 250))
            draw = ImageDraw.Draw(im)
            draw.ellipse((80, 60, 300, 280), fill=(70, 130, 210), outline=(20, 20, 30), width=4)
            draw.text((20, 330), "PATREON SAMPLE 2026", fill=(30, 30, 30))
            im.save(sample_img, format="PNG")

            for m in catalog:
                mid = m["id"]
                script_abs = ROOT / m["script"]
                if mode == "check":
                    proc = subprocess.run(
                        [sys.executable, str(script_abs), "--help"],
                        cwd=str(ROOT),
                        capture_output=True,
                        text=True,
                        timeout=25,
                    )
                    ok = (proc.returncode == 0) and bool(m["ready"])
                    report_items.append({
                        "model_id": mid,
                        "ok": ok,
                        "cli_help_ok": proc.returncode == 0,
                        "weights_ready": m["weights_ready"],
                        "script": m["script"],
                    })
                else:
                    if not m["ready"]:
                        report_items.append({"model_id": mid, "ok": False, "error": "Weights or script missing"})
                        continue
                    res = self.invoke(mid, path=str(sample_img), device=device, timeout=240)
                    report_items.append({
                        "model_id": mid,
                        "ok": res["ok"],
                        "latency_ms": res.get("latency_ms"),
                        "error": res.get("error"),
                    })

        all_ok = all(x["ok"] for x in report_items)
        return {
            "ok": all_ok,
            "mode": mode,
            "tested_count": len(report_items),
            "passed_count": sum(1 for x in report_items if x["ok"]),
            "items": report_items,
        }
