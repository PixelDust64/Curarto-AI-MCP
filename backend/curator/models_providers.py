"""Standalone configuration & inspection managers for:
1. Local Models & Environments (`workspace/config/models_catalog.yaml`)
2. External Models & Providers (`workspace/config/external_providers.yaml`)

Note: These registries are standalone configuration and connectivity-testing
layers and are intentionally not wired into active curation pipelines yet.
"""
from __future__ import annotations

import copy
import importlib.metadata as md
import importlib.util
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import yaml

from .db import now_iso
from .workspace import Workspace

MODEL_CATEGORIES: list[dict[str, str]] = [
    {"id": "classification", "label": "Classification"},
    {"id": "tagging", "label": "Tagging"},
    {"id": "detection_bbox", "label": "Bounding Box & Detection"},
    {"id": "segmentation", "label": "Segmentation & Masks"},
    {"id": "embeddings_ocr", "label": "Embeddings & OCR"},
    {"id": "other", "label": "Other / Custom"},
]

DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "id": "domain-classifier",
        "name": "Domain & Content Classifier (Pre-Fly Ensemble)",
        "category": "classification",
        "runtime": "pytorch (SigLIP-384 + DINOv2-Large)",
        "source": "Trained Pre-Fly Multilabel Heads",
        "local_path": "models/classification/prefly",
        "vram_gb": 2.6,
        "optional": False,
        "enabled": True,
        "builtin": True,
        "description": "Separates illustrations/artwork from photos, screenshots, memes, and text-heavy images.",
    },
    {
        "id": "aesthetic-quality",
        "name": "Aesthetic & Quality Scorer",
        "category": "classification",
        "runtime": "onnx / pytorch",
        "source": "local or Hugging Face (TBD)",
        "local_path": "models/classification/aesthetic-scorer",
        "vram_gb": 0.8,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "Scores visual quality, blur, compression artifacts, and aesthetic rank.",
    },
    {
        "id": "random-forest-classifier",
        "name": "Random Forest Meta-Classifier (scikit-learn)",
        "category": "classification",
        "runtime": "scikit-learn (CPU / joblib)",
        "source": "Local trained tabular & embedding meta-classifier",
        "local_path": "models/classification/random-forest",
        "vram_gb": 0.0,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "CPU decision-tree ensemble over Pre-Fly scores, image geometry, OCR/UI ratios, and metadata for fast multi-signal tie-breaking.",
    },
    {
        "id": "knn-embedding-classifier",
        "name": "K-Nearest Neighbors (KNN) Classifier (scikit-learn / FAISS)",
        "category": "classification",
        "runtime": "scikit-learn / faiss-cpu",
        "source": "Local prototype & embedding neighbor index",
        "local_path": "models/classification/knn",
        "vram_gb": 0.0,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "Non-parametric k-nearest neighbors classifier over SigLIP2/DINOv2 embeddings and labeled reference prototypes without neural retraining.",
    },
    {
        "id": "isolation-forest-anomaly",
        "name": "Isolation Forest Outlier / Anomaly Detector (scikit-learn)",
        "category": "classification",
        "runtime": "scikit-learn (CPU / joblib)",
        "source": "Unsupervised anomaly & out-of-distribution detector",
        "local_path": "models/classification/isolation-forest",
        "vram_gb": 0.0,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "Unsupervised tree-based outlier detector over visual embeddings, aspect ratios, and compression metrics to flag corrupted or off-distribution images.",
    },
    {
        "id": "phash-perceptual-hash",
        "name": "Perceptual Hash (pHash / dHash)",
        "category": "embeddings_ocr",
        "runtime": "imagehash + Pillow (CPU)",
        "source": "Built-in perceptual hashing (imagehash)",
        "local_path": "models/embeddings/phash",
        "vram_gb": 0.0,
        "optional": False,
        "enabled": True,
        "builtin": True,
        "description": "Ultra-fast 64-bit perceptual hashing (pHash/dHash) for near-duplicate clustering, compression-resilient matching, and tombstone re-ingest blocking.",
    },
    {
        "id": "redrocket-hydra-3.5",
        "name": "RedRocket Hydra 3.5",
        "category": "tagging",
        "runtime": "pytorch + pyvips",
        "source": "RedRocket / Hydra 3.5 (local weights)",
        "local_path": "models/tagging/hydra-3.5",
        "vram_gb": 6.0,
        "optional": False,
        "enabled": True,
        "builtin": True,
        "description": "High-accuracy multi-head vision tagger with fast libvips/pyvips preprocessing.",
    },
    {
        "id": "jtp-3",
        "name": "JTP-3 (Joint Tagger Project)",
        "category": "tagging",
        "runtime": "pytorch",
        "source": "RedRocket/JTP-3 (Hugging Face)",
        "local_path": "models/tagging/jtp-3",
        "vram_gb": 4.0,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "SigLIP/ViT-based booru/furry/illustration tagger.",
    },
    {
        "id": "wd-v3-onnx",
        "name": "WD-v3 ONNX Tagger (Optional Lightweight)",
        "category": "tagging",
        "runtime": "onnxruntime-gpu",
        "source": "SmilingWolf/wd-eva02-large-tagger-v3",
        "local_path": "models/tagging/wd-v3-onnx",
        "vram_gb": 2.0,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "Optional simpler/lightweight ONNX anime & general tagger (no heavy PyTorch pipeline required).",
    },
    {
        "id": "yolo-v11-bbox",
        "name": "YOLOv11 Bounding Box Detector",
        "category": "detection_bbox",
        "runtime": "ultralytics / onnx",
        "source": "ultralytics/yolo11m.pt",
        "local_path": "models/detection/yolo11m.pt",
        "vram_gb": 1.5,
        "optional": False,
        "enabled": True,
        "builtin": True,
        "description": "General object, person, and region bounding-box detection for auto-cropping and annotation.",
    },
    {
        "id": "yolo-character-face",
        "name": "Character / Face BBox Detector",
        "category": "detection_bbox",
        "runtime": "ultralytics / onnx",
        "source": "Bingsu/adetailer (face_yolov8m.pt)",
        "local_path": "models/detection/character-face.pt",
        "vram_gb": 1.0,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "Specialized bounding-box detector for characters, heads, and faces in artwork datasets.",
    },
    {
        "id": "yolo11x-watermark",
        "name": "YOLO11x Watermark & Signature Detector",
        "category": "detection_bbox",
        "runtime": "ultralytics",
        "source": "corzent/yolo11x_watermark_detection",
        "local_path": "models/detection/yolo11x_watermark.pt",
        "vram_gb": 1.8,
        "optional": True,
        "enabled": True,
        "builtin": True,
        "description": "Detects watermarks, artist headers, Patreon banners, and signatures on artwork.",
    },
    {
        "id": "lama-inpainting",
        "name": "LaMa Patch Inpainting (Watermark Removal)",
        "category": "other",
        "runtime": "onnxruntime-gpu / cpu",
        "source": "opencv/inpainting_lama (2025jan)",
        "local_path": "models/inpainting/lama/inpainting_lama_2025jan.onnx",
        "vram_gb": 1.2,
        "optional": True,
        "enabled": True,
        "builtin": True,
        "description": "Patch-based 512x512 LaMa inpainting for non-destructive watermark and signature removal.",
    },
    {
        "id": "fsr-upscale",
        "name": "AMD FidelityFX Super Resolution 1.0 (FSR CAS)",
        "category": "other",
        "runtime": "wine + FidelityFX_CLI.exe",
        "source": "PixelDust64/sd-webui-fsr-integration-for-neo",
        "local_path": "tools/sd-webui-fsr-integration-for-neo/FidelityFX-CLI/FidelityFX_CLI.exe",
        "vram_gb": 0.0,
        "optional": True,
        "enabled": True,
        "builtin": True,
        "description": "Contrast Adaptive Sharpening (CAS) upscaler (2x/3x/4x or target WxH). Requires Wine on Linux.",
    },
    {
        "id": "sam-hq",
        "name": "SAM / SAM-HQ Segmentation",
        "category": "segmentation",
        "runtime": "pytorch",
        "source": "segment_anything_hq",
        "local_path": "models/segmentation/sam_hq_vit_h.pth",
        "vram_gb": 4.5,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "High-quality instance masks and background separation from bounding boxes or point prompts.",
    },
    {
        "id": "mediapipe-landmarks",
        "name": "MediaPipe Pose & Face Landmarks",
        "category": "segmentation",
        "runtime": "mediapipe",
        "source": "mediapipe (built-in)",
        "local_path": "models/segmentation/mediapipe",
        "vram_gb": 0.5,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "Lightweight pose, hand, and facial landmark detection.",
    },
    {
        "id": "siglip2-embeddings",
        "name": "SigLIP2 Semantic Embeddings",
        "category": "embeddings_ocr",
        "runtime": "open_clip + faiss",
        "source": "open_clip / SigLIP2",
        "local_path": "models/embeddings/siglip2",
        "vram_gb": 2.5,
        "optional": False,
        "enabled": True,
        "builtin": True,
        "description": "Semantic visual embeddings for similarity search, clustering, and near-duplicate detection.",
    },
    {
        "id": "rapidocr",
        "name": "RapidOCR Text Detector",
        "category": "embeddings_ocr",
        "runtime": "rapidocr / onnx",
        "source": "rapidocr (ONNX)",
        "local_path": "models/ocr/rapidocr",
        "vram_gb": 0.5,
        "optional": True,
        "enabled": False,
        "builtin": True,
        "description": "Detects watermarks, speech bubbles, and text overlays in collected images.",
    },
]

PROVIDER_TYPES: list[dict[str, Any]] = [
    {
        "id": "local_openai",
        "label": "Local OpenAI-Compatible (Ollama / llama.cpp / vLLM / LM Studio)",
        "default_location": "local",
        "default_url": "http://127.0.0.1:11434/v1",
        "needs_api_key": False,
    },
    {
        "id": "remote_openai",
        "label": "Remote / LAN Machine (OpenAI-Compatible)",
        "default_location": "lan",
        "default_url": "http://192.168.1.100:8000/v1",
        "needs_api_key": False,
    },
    {
        "id": "remote_hydra",
        "label": "Remote / LAN Hydra Service (service.py)",
        "default_location": "lan",
        "default_url": "http://192.168.1.100:8080",
        "needs_api_key": False,
    },
    {
        "id": "beaverai",
        "label": "BeaverAI Community (OpenAI-Compatible Cloud — Free / Key)",
        "default_location": "cloud",
        "default_url": "https://net.beaverai.org/v1",
        "needs_api_key": False,
    },
    {
        "id": "openai_cloud",
        "label": "OpenAI API (Cloud / Paid)",
        "default_location": "cloud",
        "default_url": "https://api.openai.com/v1",
        "needs_api_key": True,
    },
    {
        "id": "openrouter",
        "label": "OpenRouter (Cloud / Paid)",
        "default_location": "cloud",
        "default_url": "https://openrouter.ai/api/v1",
        "needs_api_key": True,
    },
    {
        "id": "gemini_openai",
        "label": "Google Gemini (OpenAI-Compatible Cloud)",
        "default_location": "cloud",
        "default_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "needs_api_key": True,
    },
    {
        "id": "anthropic",
        "label": "Anthropic Claude (Cloud / Paid)",
        "default_location": "cloud",
        "default_url": "https://api.anthropic.com",
        "needs_api_key": True,
    },
    {
        "id": "custom_http",
        "label": "Custom HTTP / Other Provider",
        "default_location": "lan",
        "default_url": "http://127.0.0.1:8080/v1",
        "needs_api_key": False,
    },
]


def _pkg_ver(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _dir_stats(path: Path) -> tuple[bool, int, int]:
    """Return (exists_with_files, file_count, total_bytes)."""
    if not path.exists():
        return False, 0, 0
    if path.is_file():
        return True, 1, path.stat().st_size
    count = 0
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                count += 1
                total += p.stat().st_size
    except OSError:
        pass
    return count > 0, count, total


def _mask_key(raw: str | None) -> str:
    if not raw:
        return ""
    s = raw.strip()
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def detect_environments(ws: Workspace, optional_tools_cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Inspect local Python ML runtimes and optional scraper tools without heavy imports."""
    opt_cfg = optional_tools_cfg or {}
    envs: list[dict[str, Any]] = []

    # PyTorch / CUDA
    torch_ver = _pkg_ver("torch")
    cuda_info = ""
    if torch_ver:
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                cuda_info = f"CUDA {torch.version.cuda} ({torch.cuda.device_count()} GPU)"
            else:
                cuda_info = "CPU only"
        except Exception:
            cuda_info = "installed"
    envs.append({
        "id": "pytorch",
        "name": "PyTorch & CUDA",
        "group": "ml_runtime",
        "installed": torch_ver is not None,
        "version": torch_ver,
        "details": cuda_info or "Not installed",
        "optional": False,
    })

    # ONNX Runtime
    ort_ver = _pkg_ver("onnxruntime-gpu") or _pkg_ver("onnxruntime")
    ort_details = ""
    if ort_ver:
        try:
            import onnxruntime as ort  # type: ignore
            ort_details = ", ".join(ort.get_available_providers())
        except Exception:
            ort_details = "installed"
    envs.append({
        "id": "onnxruntime",
        "name": "ONNX Runtime",
        "group": "ml_runtime",
        "installed": ort_ver is not None,
        "version": ort_ver,
        "details": ort_details or "Not installed",
        "optional": False,
    })

    # Hydra / pyvips
    pyvips_ver = _pkg_ver("pyvips")
    envs.append({
        "id": "pyvips",
        "name": "Hydra / pyvips (libvips)",
        "group": "ml_runtime",
        "installed": pyvips_ver is not None,
        "version": pyvips_ver,
        "details": "High-speed image loader for Hydra/JTP" if pyvips_ver else "Not installed",
        "optional": False,
    })

    # Ultralytics YOLO + SAM
    yolo_ver = _pkg_ver("ultralytics")
    sam_ok = importlib.util.find_spec("segment_anything") is not None or importlib.util.find_spec("segment_anything_hq") is not None
    envs.append({
        "id": "vision_bbox_sam",
        "name": "Ultralytics YOLO & SAM",
        "group": "ml_runtime",
        "installed": yolo_ver is not None,
        "version": yolo_ver,
        "details": f"YOLO {yolo_ver or 'missing'} · SAM {'ready' if sam_ok else 'missing'}",
        "optional": False,
    })

    # Embeddings & OCR
    clip_ok = importlib.util.find_spec("open_clip") is not None
    faiss_ok = importlib.util.find_spec("faiss") is not None
    ocr_ver = _pkg_ver("rapidocr")
    envs.append({
        "id": "embeddings_ocr",
        "name": "SigLIP / FAISS / RapidOCR",
        "group": "ml_runtime",
        "installed": clip_ok and faiss_ok,
        "version": ocr_ver or ("ready" if clip_ok else None),
        "details": f"open_clip={'ok' if clip_ok else 'no'} · faiss={'ok' if faiss_ok else 'no'} · rapidocr={ocr_ver or 'no'}",
        "optional": False,
    })

    # Core Scrapers
    gdl_ver = _pkg_ver("gallery-dl")
    ytdlp_ver = _pkg_ver("yt-dlp")
    pw_ver = _pkg_ver("playwright")
    gecko_local = ws.p("tools", "bin", "geckodriver")
    gecko_ok = gecko_local.exists() or shutil.which("geckodriver") is not None
    envs.append({
        "id": "scrapers_core",
        "name": "Core Scrapers (gallery-dl / yt-dlp / Playwright Firefox)",
        "group": "tools",
        "installed": gdl_ver is not None,
        "version": gdl_ver,
        "details": f"gallery-dl {gdl_ver or 'missing'} · yt-dlp {ytdlp_ver or 'missing'} · playwright {pw_ver or 'missing'} · geckodriver={'ok' if gecko_ok else 'no'}",
        "optional": False,
    })

    # Optional WFDownloader (WFD)
    custom_wfd = str(opt_cfg.get("wfd_path") or "").strip()
    wfd_dir = ws.p("tools", "wfd")
    detected_wfd: Path | None = None
    if custom_wfd and Path(custom_wfd).exists():
        detected_wfd = Path(custom_wfd)
    else:
        for cand in [
            wfd_dir / "wfdownloader",
            wfd_dir / "WFD.jar",
            wfd_dir / "wfdownloader.sh",
            Path(shutil.which("wfdownloader") or ""),
        ]:
            if str(cand) and cand.is_file():
                detected_wfd = cand
                break
    envs.append({
        "id": "wfd_optional",
        "name": "WFDownloader (WFD) — Optional Bulk Downloader",
        "group": "optional_tools",
        "installed": detected_wfd is not None,
        "version": "configured" if detected_wfd else None,
        "details": (
            f"Detected at {detected_wfd}"
            if detected_wfd
            else f"Optional simpler external downloader (not installed). Place binary/jar in {wfd_dir} or configure custom path."
        ),
        "optional": True,
        "download_url": "https://www.wfdownloader.xyz/",
        "configured_path": custom_wfd,
        "default_dir": str(wfd_dir),
    })

    # Cross-vendor GPU Upscaler: Vulkan + libplacebo (NVIDIA / AMD / Intel / headless-safe)
    from .vision.upscaler import detect_fsr_runtime, detect_vulkan_placebo_runtime

    vk_rt = detect_vulkan_placebo_runtime(ws)
    sel_dev = vk_rt.get("selected_device")
    if vk_rt["ready"] and sel_dev:
        shader_tag = "FSR.glsl active" if vk_rt.get("shader_exists") else "ewa_lanczossharp + CAS"
        vk_details = f"Vulkan {sel_dev.get('api_version')} · {sel_dev.get('name')} ({sel_dev.get('type')}) · {shader_tag}"
    else:
        gpu_hint = f" · GPU: {sel_dev['name']}" if sel_dev else ""
        vk_details = f"{vk_rt.get('diagnostic') or 'Not configured'}{gpu_hint} (auto-fallback: fsr-cas-cpu)"
    envs.append({
        "id": "fsr_vulkan_placebo",
        "name": "Vulkan + libplacebo FSR Upscaler (Cross-Vendor GPU)",
        "group": "optional_tools",
        "installed": vk_rt["ready"],
        "version": sel_dev.get("api_version") if sel_dev else None,
        "details": vk_details,
        "optional": True,
        "vulkan_device": sel_dev,
        "ffmpeg_installed": vk_rt["ffmpeg_installed"],
        "libplacebo_filter": vk_rt["libplacebo_filter"],
        "shader_exists": vk_rt["shader_exists"],
    })

    # Optional Upscaler: AMD FidelityFX Super Resolution 1.0 (requires Wine on Linux)
    fsr_rt = detect_fsr_runtime(ws)
    if fsr_rt["ready"]:
        fsr_details = f"FidelityFX_CLI.exe ready · Wine: {fsr_rt['wine_path'] or 'native Windows'}"
    elif fsr_rt["exe_exists"] and not fsr_rt["wine_installed"]:
        fsr_details = "FidelityFX_CLI.exe present, but 'wine' not found in PATH (required on Linux: install wine)"
    else:
        fsr_details = "FidelityFX_CLI.exe or Wine missing"
    envs.append({
        "id": "fsr_upscaler",
        "name": "AMD FidelityFX FSR 1.0 Upscaler (Wine)",
        "group": "optional_tools",
        "installed": fsr_rt["ready"],
        "version": "v1.0.3" if fsr_rt["exe_exists"] else None,
        "details": fsr_details,
        "optional": True,
        "wine_required": fsr_rt["wine_required"],
        "wine_installed": fsr_rt["wine_installed"],
        "exe_exists": fsr_rt["exe_exists"],
        "download_url": "https://github.com/GPUOpen-Effects/FidelityFX-CLI/releases/tag/v1.0.3",
    })

    return envs


class ModelCatalogManager:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.file = ws.p("config", "models_catalog.yaml")

    def _load_raw(self) -> dict[str, Any]:
        if self.file.exists():
            data = yaml.safe_load(self.file.read_text(encoding="utf-8")) or {}
            if isinstance(data, dict):
                return data
        return {"overrides": {}, "custom": [], "optional_tools": {}}

    def _save_raw(self, data: dict[str, Any]) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    def _resolve_path(self, local_path: str) -> Path:
        p = Path(local_path).expanduser()
        return p if p.is_absolute() else (self.ws.root / p)

    def get_catalog(self) -> dict[str, Any]:
        raw = self._load_raw()
        overrides: dict[str, dict[str, Any]] = raw.get("overrides") or {}
        custom_list: list[dict[str, Any]] = raw.get("custom") or []
        opt_tools: dict[str, Any] = raw.get("optional_tools") or {}

        models: list[dict[str, Any]] = []
        for base in DEFAULT_MODELS:
            item = copy.deepcopy(base)
            if item["id"] in overrides and isinstance(overrides[item["id"]], dict):
                item.update(overrides[item["id"]])
            models.append(self._enrich(item))

        for cm in custom_list:
            if isinstance(cm, dict) and cm.get("id"):
                item = copy.deepcopy(cm)
                item["builtin"] = False
                models.append(self._enrich(item))

        return {
            "models_root": str(self.ws.p("models")),
            "categories": MODEL_CATEGORIES,
            "environments": detect_environments(self.ws, opt_tools),
            "models": models,
            "optional_tools": opt_tools,
        }

    def _enrich(self, item: dict[str, Any]) -> dict[str, Any]:
        abs_path = self._resolve_path(str(item.get("local_path") or ""))
        ready, file_count, total_bytes = _dir_stats(abs_path)
        item["resolved_path"] = str(abs_path)
        item["exists_on_disk"] = ready
        item["file_count"] = file_count
        item["size_bytes"] = total_bytes
        item["status"] = "ready" if ready else "not_downloaded"
        return item

    def add_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw = self._load_raw()
        custom_list: list[dict[str, Any]] = list(raw.get("custom") or [])
        mid = str(payload.get("id") or f"custom-{uuid.uuid4().hex[:8]}").strip()
        entry = {
            "id": mid,
            "name": str(payload.get("name") or "Custom Model").strip(),
            "category": str(payload.get("category") or "other").strip(),
            "runtime": str(payload.get("runtime") or "pytorch").strip(),
            "source": str(payload.get("source") or "local").strip(),
            "local_path": str(payload.get("local_path") or f"models/custom/{mid}").strip(),
            "vram_gb": float(payload.get("vram_gb") or 0.0),
            "optional": True,
            "enabled": bool(payload.get("enabled", True)),
            "builtin": False,
            "description": str(payload.get("description") or "").strip(),
        }
        custom_list.append(entry)
        raw["custom"] = custom_list
        self._save_raw(raw)
        return self._enrich(entry)

    def update_model(self, model_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        raw = self._load_raw()
        allowed = {"name", "category", "runtime", "source", "local_path", "vram_gb", "enabled", "description"}
        clean_patch = {k: v for k, v in patch.items() if k in allowed and v is not None}

        # Check builtin first
        for base in DEFAULT_MODELS:
            if base["id"] == model_id:
                overrides = dict(raw.get("overrides") or {})
                cur = dict(overrides.get(model_id) or {})
                cur.update(clean_patch)
                overrides[model_id] = cur
                raw["overrides"] = overrides
                self._save_raw(raw)
                merged = copy.deepcopy(base)
                merged.update(cur)
                return self._enrich(merged)

        # Check custom
        custom_list = list(raw.get("custom") or [])
        for cm in custom_list:
            if cm.get("id") == model_id:
                cm.update(clean_patch)
                raw["custom"] = custom_list
                self._save_raw(raw)
                return self._enrich(copy.deepcopy(cm))

        raise KeyError(f"Model '{model_id}' not found")

    def delete_model(self, model_id: str) -> None:
        raw = self._load_raw()
        custom_list = [cm for cm in (raw.get("custom") or []) if cm.get("id") != model_id]
        if len(custom_list) == len(raw.get("custom") or []):
            raise KeyError(f"Custom model '{model_id}' not found (built-in models cannot be deleted)")
        raw["custom"] = custom_list
        self._save_raw(raw)

    def update_optional_tools(self, patch: dict[str, Any]) -> dict[str, Any]:
        raw = self._load_raw()
        opt = dict(raw.get("optional_tools") or {})
        for k in ("wfd_path",):
            if k in patch:
                opt[k] = str(patch[k] or "").strip()
        raw["optional_tools"] = opt
        self._save_raw(raw)
        return self.get_catalog()


class ExternalProviderManager:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.file = ws.p("config", "external_providers.yaml")

    def _load(self) -> list[dict[str, Any]]:
        if self.file.exists():
            data = yaml.safe_load(self.file.read_text(encoding="utf-8")) or []
            if isinstance(data, list):
                return data
        return []

    def _save(self, items: list[dict[str, Any]]) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(yaml.safe_dump(items, allow_unicode=True, sort_keys=False), encoding="utf-8")
        try:
            os.chmod(self.file, 0o600)
        except OSError:
            pass

    def _public(self, item: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(item)
        raw_key = str(out.pop("api_key", "") or "")
        out["has_api_key"] = bool(raw_key.strip())
        out["api_key_masked"] = _mask_key(raw_key)
        return out

    def list_providers(self) -> dict[str, Any]:
        items = [self._public(p) for p in self._load()]
        return {
            "provider_types": PROVIDER_TYPES,
            "providers": items,
        }

    def add_provider(self, payload: dict[str, Any]) -> dict[str, Any]:
        items = self._load()
        pid = uuid.uuid4().hex[:10]
        entry = {
            "id": pid,
            "name": str(payload.get("name") or "New Provider").strip(),
            "provider_type": str(payload.get("provider_type") or "local_openai").strip(),
            "location": str(payload.get("location") or "local").strip(),
            "base_url": str(payload.get("base_url") or "").strip().rstrip("/"),
            "model_id": str(payload.get("model_id") or "").strip(),
            "api_key": str(payload.get("api_key") or "").strip(),
            "capabilities": list(payload.get("capabilities") or ["vision", "tagging"]),
            "enabled": bool(payload.get("enabled", True)),
            "notes": str(payload.get("notes") or "").strip(),
            "created_at": now_iso(),
            "last_test": None,
        }
        items.append(entry)
        self._save(items)
        return self._public(entry)

    def update_provider(self, provider_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        items = self._load()
        for it in items:
            if it.get("id") == provider_id:
                for k in ("name", "provider_type", "location", "base_url", "model_id", "capabilities", "enabled", "notes"):
                    if k in patch and patch[k] is not None:
                        val = patch[k]
                        if k == "base_url" and isinstance(val, str):
                            val = val.strip().rstrip("/")
                        it[k] = val
                if "api_key" in patch and patch["api_key"] is not None:
                    it["api_key"] = str(patch["api_key"]).strip()
                self._save(items)
                return self._public(it)
        raise KeyError(f"Provider '{provider_id}' not found")

    def delete_provider(self, provider_id: str) -> None:
        items = self._load()
        kept = [it for it in items if it.get("id") != provider_id]
        if len(kept) == len(items):
            raise KeyError(f"Provider '{provider_id}' not found")
        self._save(kept)

    def test_provider(self, provider_id: str) -> dict[str, Any]:
        items = self._load()
        target = next((it for it in items if it.get("id") == provider_id), None)
        if not target:
            raise KeyError(f"Provider '{provider_id}' not found")

        base_url = str(target.get("base_url") or "").strip().rstrip("/")
        if not base_url:
            result = {
                "ok": False,
                "status_code": None,
                "latency_ms": 0,
                "models_found": [],
                "message": "Base URL is empty.",
                "tested_at": now_iso(),
            }
            target["last_test"] = result
            self._save(items)
            return {"provider": self._public(target), "test": result}

        ptype = str(target.get("provider_type") or "local_openai")
        api_key = str(target.get("api_key") or "").strip()
        headers: dict[str, str] = {"Accept": "application/json"}

        if ptype == "remote_hydra":
            probe_url = f"{base_url}/info"
        elif ptype == "anthropic":
            probe_url = f"{base_url}/v1/models" if not base_url.endswith("/v1") else f"{base_url}/models"
            if api_key:
                headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
        else:
            probe_url = base_url if base_url.endswith("/models") else f"{base_url}/models"
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.perf_counter()
        models_found: list[str] = []
        try:
            with httpx.Client(timeout=8.0, follow_redirects=True) as client:
                resp = client.get(probe_url, headers=headers)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            ok = 200 <= resp.status_code < 300
            msg = f"HTTP {resp.status_code} ({probe_url})"
            try:
                body = resp.json()
                if isinstance(body, dict) and isinstance(body.get("data"), list):
                    raw_items = [m for m in body["data"] if isinstance(m, dict) and (m.get("id") or m.get("name"))]
                    has_vis_meta = any(isinstance(m.get("capabilities"), dict) and "vision" in m["capabilities"] for m in raw_items)
                    want_vision = "vision" in (target.get("capabilities") or [])
                    if has_vis_meta and want_vision:
                        raw_items = [
                            m for m in raw_items
                            if str((m.get("capabilities") or {}).get("vision") or "").lower() not in ("", "no", "false", "none")
                        ]
                    models_found = [str(m.get("id") or m.get("name")) for m in raw_items][:50]
                elif isinstance(body, dict) and isinstance(body.get("models"), list):
                    models_found = [str(m.get("name") or m.get("id") or m) for m in body["models"]][:50]
                elif isinstance(body, dict) and ptype == "remote_hydra":
                    msg = f"Hydra reachable: {body.get('model') or body.get('status') or 'OK'}"
            except Exception:
                pass
            if ok and models_found:
                msg = f"Connected — {len(models_found)} model(s) discovered."
            elif ok:
                msg = f"Connected (HTTP {resp.status_code})."
            result = {
                "ok": ok,
                "status_code": resp.status_code,
                "latency_ms": latency_ms,
                "models_found": models_found,
                "message": msg,
                "tested_at": now_iso(),
            }
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            result = {
                "ok": False,
                "status_code": None,
                "latency_ms": latency_ms,
                "models_found": [],
                "message": f"Connection failed: {str(exc)[:220]}",
                "tested_at": now_iso(),
            }

        target["last_test"] = result
        self._save(items)
        return {"provider": self._public(target), "test": result}
