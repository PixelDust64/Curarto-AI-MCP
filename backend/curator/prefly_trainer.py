"""Automated Local VLM Dataset Analyzer & Pre-Fly Train/Tune Engine.

Supports:
1. Automated 2-pass local VLM analysis on `workspace/sandbox/prefly_by_category/`:
   - Pass 1: Natural-language `.txt` description (saved for human inspection only; NOT used in automated scoring).
   - Pass 2: Ranked preference JSON (`.json`) ordering available classes from best to least fit
     (e.g., for a dog photo: `[{"category": "photos_animals", "score": 0.96}, ...]`), enabling
     multi-label discovery without duplicating files on disk.
2. UI-triggered Training & Tuning for `SigLIP-384` and/or `DINOv2-Large` in:
   - `multiclass` (Softmax, 1 winner per image)
   - `multilabel` (Sigmoid + BCEWithLogitsLoss + per-class 50/50 F1 threshold tuning)
"""
from __future__ import annotations

import asyncio
import base64
import collections
import hashlib
import io
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageOps

from .db import jdump, jload, now_iso
from .events import EventBus
from .models_providers import ExternalProviderManager
from .prefly import ART_CLASS, PREFLY_MODELS
from .workspace import Workspace

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif", ".avif", ".jfif"}

DEFAULT_CAPTION_PROMPT = (
    "You are an objective visual captioner. Describe this image in 2 to 4 concise natural-language English sentences. "
    "State the visual medium (illustration, painting, real photograph, screenshot/UI, meme/comic, chart/diagram, or product), "
    "the main subject, and any visible text or UI elements. Output plain text only."
)


def _normalize_openai_v1_url(raw_url: str) -> str:
    u = (raw_url or "").strip().rstrip("/")
    if not u:
        return ""
    if u.endswith("/v1") or "/v1/" in u:
        return u
    return f"{u}/v1"


def _encode_b64(path: Path, max_side: int = 768) -> str:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _clean_text(raw: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    return re.sub(r"\s+", " ", t).strip()


def _parse_ranked_json(raw: str, valid_classes: list[str]) -> dict[str, Any]:
    t = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return {"ok": False, "ranked_categories": [], "reason": t[:200]}
    try:
        obj = json.loads(m.group(0))
        raw_ranked = obj.get("ranked_categories") or []
        valid_set = set(valid_classes)
        cleaned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in raw_ranked:
            if not isinstance(entry, dict):
                continue
            cat = str(entry.get("category") or "").strip()
            if cat in valid_set and cat not in seen:
                score = float(entry.get("score") or 0.0)
                score = max(0.0, min(1.0, score))
                cleaned.append({"category": cat, "score": round(score, 4)})
                seen.add(cat)
        cleaned.sort(key=lambda x: x["score"], reverse=True)
        if not cleaned:
            return {"ok": False, "ranked_categories": [], "reason": str(obj.get("reason") or t[:160])}
        return {
            "ok": True,
            "ranked_categories": cleaned,
            "reason": str(obj.get("reason") or "")[:240],
        }
    except Exception:
        return {"ok": False, "ranked_categories": [], "reason": t[:200]}


def _build_ranked_prompt(classes: list[str]) -> str:
    hints = {
        "Realartworks": "Clean intentional digital/traditional illustration, painting, character art, sketch, or finished artwork.",
        "charts_infographics_text": "Charts, graphs, diagrams, infographics, tables, slides, or text documents.",
        "memes_comics_shitpost": "Memes, reaction images, comic strips with jokes/dialogue, shitposts, or humorous text overlays.",
        "photos_animals": "Real photographs where the main subject is an animal or pet.",
        "photos_people_irl": "Real everyday photographs of people, selfies, food, landscapes, rooms, or IRL scenes.",
        "products_books_packaging": "Retail product shots, medicine/food/cosmetic boxes/bottles, book covers, or merch banners.",
        "randomobjects": "Real photographs of isolated everyday objects, toys, currency, hardware, or items.",
        "screenshots_ui": "Screenshots of websites, social feeds, search tabs, chat logs, settings menus, or phone/desktop UI.",
        "stylized_ai_or_misc_art": "Stylized AI art, multi-view character ref sheets with text boxes, or misc graphics.",
    }
    lines = ["You are a strict dataset curation judge. Evaluate which categories fit this image."]
    lines.append("Available categories:")
    for c in classes:
        lines.append(f"- {c}: {hints.get(c, 'Dataset category.')}")
    lines.append(
        "Return a ranked list `ranked_categories` ordered from MOST fitting (#1) to LEAST fitting, "
        "including at least the top 3 relevant categories with a relevance score in [0.0, 1.0]. "
        "For example, a photo of a dog should have `photos_animals` first (e.g. 0.96). "
        "If multiple categories genuinely apply (e.g. a screenshot of a people search tab), give high scores to BOTH "
        "(`screenshots_ui` and `photos_people_irl`). Output valid JSON only."
    )
    return "\n".join(lines)


class _LabCancelled(Exception):
    """Raised internally when the user stops VLM analysis or training."""


class PreFlyLabManager:
    """Manages UI-driven Local VLM dataset analysis and Pre-Fly model training/tuning."""

    def __init__(self, ws: Workspace, bus: EventBus, providers: ExternalProviderManager, settings: Any = None):
        self.ws = ws
        self.bus = bus
        self.providers = providers
        self.settings = settings
        self.dataset_root = ws.p("sandbox", "prefly_by_category")
        self.models_dir = ws.p("models", "classification", "prefly")
        self.analysis_file = ws.p("state", "prefly_vlm_analysis.json")
        self.training_file = ws.p("state", "prefly_training_report.json")
        self.manifest_file = self.dataset_root / "multilabel_manifest.json"

        self._lock = threading.Lock()
        self._vlm_cancel = threading.Event()
        self._train_cancel = threading.Event()
        self._vlm_state: dict[str, Any] = {
            "status": "idle",  # idle | running | completed | cancelled | error
            "stage": "",
            "processed": 0,
            "total": 0,
            "provider_name": "",
            "model_id": "",
            "started_at": None,
            "finished_at": None,
            "error": None,
        }
        self._train_state: dict[str, Any] = {
            "status": "idle",  # idle | running | completed | cancelled | error
            "stage": "",
            "processed": 0,
            "total": 0,
            "mode": "multiclass",
            "started_at": None,
            "finished_at": None,
            "error": None,
        }

    def _dataset_classes(self) -> list[str]:
        if not self.dataset_root.exists():
            return []
        return sorted(
            d.name for d in self.dataset_root.iterdir()
            if d.is_dir() and d.name != "extras"
        )

    def _dataset_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self._dataset_classes():
            n = sum(1 for p in (self.dataset_root / c).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            counts[c] = n
        return counts

    def status(self) -> dict[str, Any]:
        analysis = jload(self.analysis_file.read_text(encoding="utf-8"), {}) if self.analysis_file.exists() else {}
        training = jload(self.training_file.read_text(encoding="utf-8"), {}) if self.training_file.exists() else {}
        with self._lock:
            vst = dict(self._vlm_state)
            tst = dict(self._train_state)
        return {
            "dataset_root": str(self.dataset_root),
            "classes": self._dataset_counts(),
            "total_images": sum(self._dataset_counts().values()),
            "vlm": vst,
            "vlm_report": analysis.get("summary") if isinstance(analysis, dict) else None,
            "vlm_disagreements": (analysis.get("disagreements") or [])[:40] if isinstance(analysis, dict) else [],
            "train": tst,
            "training_report": training if isinstance(training, dict) and training else None,
        }

    # ------------------------------------------------------------------
    # 1. Automated Local VLM Dataset Analysis (Description .txt + Ranked JSON)
    # ------------------------------------------------------------------
    def start_vlm_analysis(
        self,
        *,
        provider_id: str,
        model_override: str | None = None,
        overwrite: bool = False,
        max_images: int = 0,
        secondary_threshold: float = 0.55,
        concurrency: int = 2,
    ) -> dict[str, Any]:
        with self._lock:
            if self._vlm_state["status"] == "running":
                return self.status()
            self._vlm_cancel.clear()

        raw_provs = self.providers._load()
        prov = next((p for p in raw_provs if p.get("id") == provider_id), None)
        if not prov:
            raise ValueError(f"Configured provider '{provider_id}' not found.")

        base_url = _normalize_openai_v1_url(str(prov.get("base_url") or ""))
        model_id = (model_override or prov.get("model_id") or "").strip()
        api_key = str(prov.get("api_key") or "").strip()
        if not base_url or not model_id:
            raise ValueError("Provider must have both base_url and model_id configured.")

        classes = self._dataset_classes()
        if len(classes) < 2:
            raise ValueError("Need at least 2 category folders in prefly_by_category/.")

        with self._lock:
            self._vlm_state = {
                "status": "running",
                "stage": f"Connecting to {prov.get('name')} ({model_id})...",
                "processed": 0,
                "total": 0,
                "provider_name": str(prov.get("name") or ""),
                "model_id": model_id,
                "started_at": now_iso(),
                "finished_at": None,
                "error": None,
            }
        self.bus.publish("prefly_lab", self.status())

        t = threading.Thread(
            target=self._run_vlm_worker,
            args=(base_url, model_id, api_key, classes, overwrite, max_images, secondary_threshold, concurrency),
            name="prefly-vlm-analyzer",
            daemon=True,
        )
        t.start()
        return self.status()

    def stop_vlm_analysis(self) -> dict[str, Any]:
        with self._lock:
            if self._vlm_state["status"] == "running":
                self._vlm_cancel.set()
                self._vlm_state["stage"] = "Stopping VLM analysis..."
        self.bus.publish("prefly_lab", self.status())
        return self.status()

    def _run_vlm_worker(
        self,
        base_url: str,
        model_id: str,
        api_key: str,
        classes: list[str],
        overwrite: bool,
        max_images: int,
        secondary_threshold: float,
        concurrency: int,
    ) -> None:
        try:
            items: list[tuple[Path, str]] = []
            for c in classes:
                for p in sorted((self.dataset_root / c).iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        items.append((p, c))
            if max_images > 0:
                items = items[:max_images]

            with self._lock:
                self._vlm_state["total"] = len(items)
                self._vlm_state["stage"] = f"Analyzing {len(items)} images with {model_id}..."
            self.bus.publish("prefly_lab", {"vlm": dict(self._vlm_state)})

            results = asyncio.run(
                self._async_analyze_all(
                    base_url=base_url,
                    model_id=model_id,
                    api_key=api_key,
                    classes=classes,
                    items=items,
                    overwrite=overwrite,
                    secondary_threshold=secondary_threshold,
                    concurrency=max(1, min(8, concurrency)),
                )
            )

            if self._vlm_cancel.is_set():
                raise _LabCancelled()

            # Build multi-label manifest (folder = primary anchor; VLM secondary >= threshold)
            manifest: dict[str, Any] = {}
            for r in results:
                if not r.get("ok"):
                    continue
                p = Path(r["path"])
                if not p.exists():
                    continue
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
                labels = [r["folder"]]
                for sc in r.get("secondary_categories") or []:
                    # Safety: do not auto-tag non-art folders with Realartworks without review
                    if sc == ART_CLASS and r["folder"] != ART_CLASS:
                        continue
                    if sc not in labels:
                        labels.append(sc)
                manifest[sha] = {
                    "file": r["file"],
                    "primary_folder": r["folder"],
                    "labels": labels,
                    "top1_vlm": r["top1_category"],
                    "ranked_categories": r["ranked_categories"][:4],
                    "model": model_id,
                }
            self.manifest_file.write_text(jdump(manifest), encoding="utf-8")

            ok_rows = [r for r in results if r.get("ok")]
            matches = sum(1 for r in ok_rows if r.get("top1_category") == r.get("folder"))
            multilabel_count = sum(1 for r in ok_rows if len(r.get("secondary_categories") or []) > 0)
            disagreements = [
                {
                    "file": r["file"],
                    "folder": r["folder"],
                    "path": r["path"],
                    "top1_category": r["top1_category"],
                    "top1_score": r["top1_score"],
                    "ranked_categories": r["ranked_categories"][:3],
                    "reason": r["reason"],
                }
                for r in ok_rows
                if r.get("top1_category") != r.get("folder")
            ]
            disagreements.sort(key=lambda x: x["top1_score"], reverse=True)

            report = {
                "summary": {
                    "model_id": model_id,
                    "total": len(items),
                    "succeeded": len(ok_rows),
                    "top1_folder_match": matches,
                    "top1_folder_match_pct": round(matches / max(1, len(ok_rows)) * 100.0, 1),
                    "multi_label_candidates": multilabel_count,
                    "secondary_threshold": secondary_threshold,
                    "finished_at": now_iso(),
                },
                "disagreements": disagreements,
                "items": results,
            }
            self.analysis_file.parent.mkdir(parents=True, exist_ok=True)
            self.analysis_file.write_text(jdump(report), encoding="utf-8")

            with self._lock:
                self._vlm_state["status"] = "completed"
                self._vlm_state["processed"] = len(items)
                self._vlm_state["finished_at"] = now_iso()
                self._vlm_state["stage"] = f"Completed ({len(ok_rows)}/{len(items)} analyzed)"
            self.bus.publish("prefly_lab", self.status())
        except _LabCancelled:
            with self._lock:
                self._vlm_state["status"] = "cancelled"
                self._vlm_state["finished_at"] = now_iso()
                self._vlm_state["stage"] = f"Stopped ({self._vlm_state.get('processed', 0)}/{self._vlm_state.get('total', 0)})"
            self.bus.publish("prefly_lab", self.status())
        except Exception as exc:
            with self._lock:
                self._vlm_state["status"] = "error"
                self._vlm_state["error"] = str(exc)[:300]
                self._vlm_state["stage"] = "Error"
            self.bus.publish("prefly_lab", self.status())

    async def _async_analyze_all(
        self,
        *,
        base_url: str,
        model_id: str,
        api_key: str,
        classes: list[str],
        items: list[tuple[Path, str]],
        overwrite: bool,
        secondary_threshold: float,
        concurrency: int,
    ) -> list[dict[str, Any]]:
        cls_prompt = _build_ranked_prompt(classes)
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "prefly_ranked_preferences",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "ranked_categories": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "category": {"type": "string", "enum": classes},
                                    "score": {"type": "number"},
                                },
                                "required": ["category", "score"],
                                "additionalProperties": False,
                            },
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["ranked_categories", "reason"],
                    "additionalProperties": False,
                },
            },
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        sem = asyncio.Semaphore(concurrency)
        done_cnt = {"n": 0}
        out: list[dict[str, Any]] = []

        async def _one(client: httpx.AsyncClient, img_path: Path, folder: str) -> dict[str, Any]:
            async with sem:
                if self._vlm_cancel.is_set():
                    return {"file": img_path.name, "folder": folder, "path": str(img_path), "ok": False, "reason": "cancelled"}
                tx_path = img_path.with_suffix(".txt")
                js_path = img_path.with_suffix(".json")
                if not overwrite and tx_path.exists() and js_path.exists():
                    try:
                        meta = json.loads(js_path.read_text(encoding="utf-8", errors="replace"))
                        if meta.get("model") == model_id and isinstance(meta.get("ranked_categories"), list) and meta["ranked_categories"]:
                            ranked = meta["ranked_categories"]
                            top1 = ranked[0]["category"]
                            sec = [x["category"] for x in ranked[1:] if float(x.get("score", 0)) >= secondary_threshold]
                            done_cnt["n"] += 1
                            return {
                                "file": img_path.name,
                                "folder": folder,
                                "path": str(img_path),
                                "ok": True,
                                "cached": True,
                                "top1_category": top1,
                                "top1_score": float(ranked[0].get("score", 0)),
                                "secondary_categories": sec,
                                "ranked_categories": ranked,
                                "reason": str(meta.get("reason") or ""),
                            }
                    except Exception:
                        pass

                b64 = await asyncio.to_thread(_encode_b64, img_path)
                cap = ""
                last_err = ""
                for _ in range(2):
                    try:
                        r1 = await client.post(
                            f"{base_url}/chat/completions",
                            headers=headers,
                            json={
                                "model": model_id,
                                "messages": [
                                    {"role": "system", "content": DEFAULT_CAPTION_PROMPT},
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "text", "text": "Describe this image in natural English."},
                                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                        ],
                                    },
                                ],
                                "reasoning_effort": "none",
                                "max_tokens": 220,
                                "temperature": 0.2,
                            },
                        )
                        if r1.status_code == 200:
                            cap = _clean_text((((r1.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
                            if cap:
                                tx_path.write_text(cap + "\n", encoding="utf-8")
                                break
                        else:
                            last_err = f"Pass1 HTTP {r1.status_code}: {r1.text[:140]}"
                    except Exception as exc:
                        last_err = str(exc)[:140]

                parsed: dict[str, Any] = {"ok": False, "ranked_categories": [], "reason": ""}
                for _ in range(2):
                    try:
                        r2 = await client.post(
                            f"{base_url}/chat/completions",
                            headers=headers,
                            json={
                                "model": model_id,
                                "messages": [
                                    {"role": "system", "content": cls_prompt},
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "text", "text": "Rank the matching categories in JSON order of preference."},
                                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                        ],
                                    },
                                ],
                                "response_format": schema,
                                "reasoning_effort": "none",
                                "max_tokens": 280,
                                "temperature": 0.05,
                            },
                        )
                        if r2.status_code == 200:
                            raw_c = (((r2.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                            parsed = _parse_ranked_json(raw_c, classes)
                            if parsed["ok"]:
                                break
                        else:
                            last_err = f"Pass2 HTTP {r2.status_code}: {r2.text[:140]}"
                    except Exception as exc:
                        last_err = str(exc)[:140]

                done_cnt["n"] += 1
                if done_cnt["n"] % 10 == 0 or done_cnt["n"] == len(items):
                    with self._lock:
                        self._vlm_state["processed"] = done_cnt["n"]
                    self.bus.publish("prefly_lab", {"vlm": dict(self._vlm_state)})

                if not parsed["ok"]:
                    return {
                        "file": img_path.name,
                        "folder": folder,
                        "path": str(img_path),
                        "ok": False,
                        "top1_category": "",
                        "top1_score": 0.0,
                        "secondary_categories": [],
                        "ranked_categories": [],
                        "reason": parsed.get("reason") or last_err or "failed",
                    }

                ranked = parsed["ranked_categories"]
                top1 = ranked[0]["category"]
                sec = [x["category"] for x in ranked[1:] if x["score"] >= secondary_threshold]
                sidecar = {
                    "model": model_id,
                    "file": img_path.name,
                    "current_folder": folder,
                    "category": top1,
                    "ranked_categories": ranked,
                    "secondary_categories": sec,
                    "reason": parsed["reason"],
                }
                js_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                return {
                    "file": img_path.name,
                    "folder": folder,
                    "path": str(img_path),
                    "ok": True,
                    "cached": False,
                    "top1_category": top1,
                    "top1_score": float(ranked[0]["score"]),
                    "secondary_categories": sec,
                    "ranked_categories": ranked,
                    "reason": parsed["reason"],
                }

        limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 2)
        async with httpx.AsyncClient(timeout=180.0, limits=limits) as client:
            for i in range(0, len(items), 25):
                if self._vlm_cancel.is_set():
                    break
                chunk = items[i : i + 25]
                res_chunk = await asyncio.gather(*[_one(client, p, f) for p, f in chunk])
                out.extend(res_chunk)
        return out

    # ------------------------------------------------------------------
    # 2. UI-Driven Train & Tune (Multi-Class Softmax OR Multi-Label Sigmoid)
    # ------------------------------------------------------------------
    def start_training(
        self,
        *,
        models: list[str] | None = None,
        mode: str = "multiclass",
        epochs: int = 200,
        lr: float = 1.5e-3,
        dropout: float = 0.35,
        use_vlm_multilabel: bool = True,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._train_state["status"] == "running":
                return self.status()
            self._train_cancel.clear()

        chosen = [m for m in (models or ["siglip384", "dinov2_large"]) if m in {x["id"] for x in PREFLY_MODELS}]
        if not chosen:
            chosen = ["siglip384", "dinov2_large"]
        mode_norm = "multilabel" if str(mode).lower() == "multilabel" else "multiclass"
        default_bs = int(self.settings.get("prefly.batch_size", 64) if self.settings else 64)
        bs = max(8, min(512, int(batch_size or default_bs)))

        classes = self._dataset_classes()
        if len(classes) < 2 or ART_CLASS not in classes:
            raise ValueError(f"Dataset must contain '{ART_CLASS}' and at least one slop folder.")

        with self._lock:
            self._train_state = {
                "status": "running",
                "stage": f"Preparing {mode_norm} training ({', '.join(chosen)}, bs={bs})...",
                "processed": 0,
                "total": len(chosen) * 2,
                "mode": mode_norm,
                "started_at": now_iso(),
                "finished_at": None,
                "error": None,
            }
        self.bus.publish("prefly_lab", self.status())

        t = threading.Thread(
            target=self._run_train_worker,
            args=(chosen, mode_norm, classes, max(40, min(600, epochs)), float(lr), float(dropout), use_vlm_multilabel, bs),
            name="prefly-trainer",
            daemon=True,
        )
        t.start()
        return self.status()

    def stop_training(self) -> dict[str, Any]:
        with self._lock:
            if self._train_state["status"] == "running":
                self._train_cancel.set()
                self._train_state["stage"] = "Stopping training..."
        self.bus.publish("prefly_lab", self.status())
        return self.status()

    def _run_train_worker(
        self,
        chosen: list[str],
        mode: str,
        classes: list[str],
        epochs: int,
        lr: float,
        dropout: float,
        use_vlm_multilabel: bool,
        batch_size: int = 64,
    ) -> None:
        try:
            import open_clip  # type: ignore
            import timm  # type: ignore
            import torch
            import torch.nn as nn
            import torch.nn.functional as F

            c2i = {c: i for i, c in enumerate(classes)}
            n_c = len(classes)
            paths: list[Path] = []
            y_primary: list[int] = []
            manifest = jload(self.manifest_file.read_text(encoding="utf-8"), {}) if (use_vlm_multilabel and self.manifest_file.exists()) else {}

            for c in classes:
                for p in sorted((self.dataset_root / c).iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        paths.append(p)
                        y_primary.append(c2i[c])

            y_arr = np.array(y_primary, dtype=np.int64)
            Y_multi = np.zeros((len(paths), n_c), dtype=np.float32)
            for idx, (p, cls_idx) in enumerate(zip(paths, y_primary)):
                Y_multi[idx, cls_idx] = 1.0
                if mode == "multilabel" and use_vlm_multilabel and manifest:
                    sha = hashlib.sha256(p.read_bytes()).hexdigest()
                    entry = manifest.get(sha)
                    if isinstance(entry, dict):
                        for lbl in entry.get("labels") or []:
                            if lbl in c2i:
                                Y_multi[idx, c2i[lbl]] = 1.0

            # Stratified 50/50 split on primary folder
            rng = np.random.default_rng(42)
            half_a, half_b = [], []
            for c in range(n_c):
                idx = np.where(y_arr == c)[0]
                rng.shuffle(idx)
                mid = len(idx) // 2
                if mid == 0:
                    half_a.extend(idx.tolist())
                else:
                    half_a.extend(idx[:mid].tolist())
                    half_b.extend(idx[mid:].tolist())
            idx_a = np.array(sorted(half_a), dtype=np.int64)
            idx_b = np.array(sorted(half_b), dtype=np.int64)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.models_dir.mkdir(parents=True, exist_ok=True)
            model_oof: dict[str, np.ndarray] = {}
            step_done = 0

            def _fit_head(X_tr: np.ndarray, y_tr_idx: np.ndarray, Y_tr_m: np.ndarray, kind: str):
                mu, sd = X_tr.mean(0, keepdims=True), X_tr.std(0, keepdims=True) + 1e-6
                Xt = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
                torch.manual_seed(42)
                if kind == "lin":
                    clf = nn.Linear(X_tr.shape[1], n_c)
                    opt = torch.optim.AdamW(clf.parameters(), lr=lr * 2.0, weight_decay=0.05)
                    n_ep = max(60, int(epochs * 0.9))
                else:
                    clf = nn.Sequential(
                        nn.Linear(X_tr.shape[1], 256),
                        nn.LayerNorm(256),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(256, n_c),
                    )
                    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=0.05)
                    n_ep = epochs

                if mode == "multiclass":
                    cnt = np.bincount(y_tr_idx, minlength=n_c).astype(np.float32)
                    w = np.zeros_like(cnt)
                    m = cnt > 0
                    w[m] = 1.0 / np.sqrt(cnt[m])
                    w[m] /= max(1e-6, w[m].mean())
                    cw = torch.tensor(w, dtype=torch.float32)
                    yt = torch.tensor(y_tr_idx, dtype=torch.long)
                    clf.train()
                    for _ in range(n_ep):
                        if self._train_cancel.is_set():
                            raise _LabCancelled()
                        opt.zero_grad()
                        F.cross_entropy(clf(Xt), yt, weight=cw, label_smoothing=0.05).backward()
                        opt.step()
                else:
                    pos_cnt = Y_tr_m.sum(0)
                    neg_cnt = len(Y_tr_m) - pos_cnt
                    pw = np.clip(np.sqrt(np.maximum(1.0, neg_cnt) / np.maximum(1.0, pos_cnt)), 1.0, 6.0)
                    pos_w = torch.tensor(pw, dtype=torch.float32)
                    Ym = torch.tensor(Y_tr_m, dtype=torch.float32)
                    clf.train()
                    for _ in range(n_ep):
                        if self._train_cancel.is_set():
                            raise _LabCancelled()
                        opt.zero_grad()
                        F.binary_cross_entropy_with_logits(clf(Xt), Ym, pos_weight=pos_w).backward()
                        opt.step()
                clf.eval()
                return clf, mu, sd

            for mid in chosen:
                meta = next(m for m in PREFLY_MODELS if m["id"] == mid)
                with self._lock:
                    self._train_state["stage"] = f"Extracting embeddings ({mid})..."
                self.bus.publish("prefly_lab", {"train": dict(self._train_state)})

                if mid == "siglip384":
                    backbone, _, transform = open_clip.create_model_and_transforms(meta["backbone"], pretrained="webli")
                    backbone = backbone.to(device).eval()
                    enc = backbone.encode_image
                else:
                    backbone = timm.create_model(meta["backbone"], pretrained=True, num_classes=0)
                    cfg = timm.data.resolve_model_data_config(backbone)
                    transform = timm.data.create_transform(**cfg, is_training=False)
                    backbone = backbone.to(device).eval()
                    enc = backbone

                embs = []
                bs = max(8, min(512, int(batch_size or 64)))
                try:
                    for i in range(0, len(paths), bs):
                        if self._train_cancel.is_set():
                            raise _LabCancelled()
                        batch = []
                        for p in paths[i : i + bs]:
                            try:
                                with Image.open(p) as im:
                                    batch.append(transform(ImageOps.exif_transpose(im).convert("RGB")))
                            except Exception:
                                batch.append(transform(Image.new("RGB", (384, 384), (0, 0, 0))))
                        x = torch.stack(batch).to(device)
                        with torch.no_grad(), torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                            e = enc(x)
                            e = e / e.norm(dim=-1, keepdim=True)
                        embs.append(e.float().cpu().numpy())
                finally:
                    del backbone
                    if device == "cuda":
                        torch.cuda.empty_cache()

                E = np.vstack(embs)
                step_done += 1
                with self._lock:
                    self._train_state["processed"] = step_done
                    self._train_state["stage"] = f"Tuning 50/50 & training final {mid} ({mode})..."
                self.bus.publish("prefly_lab", {"train": dict(self._train_state)})

                oof = np.zeros((len(paths), n_c), dtype=np.float32)
                for tr_idx, va_idx in [(idx_a, idx_b), (idx_b, idx_a)]:
                    cl, m1, s1 = _fit_head(E[tr_idx], y_arr[tr_idx], Y_multi[tr_idx], "lin")
                    cm, m2, s2 = _fit_head(E[tr_idx], y_arr[tr_idx], Y_multi[tr_idx], "mlp")
                    with torch.no_grad():
                        act = torch.softmax if mode == "multiclass" else torch.sigmoid
                        z1 = cl(torch.tensor((E[va_idx] - m1) / s1, dtype=torch.float32))
                        z2 = cm(torch.tensor((E[va_idx] - m2) / s2, dtype=torch.float32))
                        p1 = act(z1, dim=-1).numpy() if mode == "multiclass" else act(z1).numpy()
                        p2 = act(z2, dim=-1).numpy() if mode == "multiclass" else act(z2).numpy()
                    oof[va_idx] = 0.45 * p1 + 0.55 * p2
                model_oof[mid] = oof

                # Tune per-class thresholds on out-of-sample predictions for multilabel
                thresholds = [0.5] * n_c
                if mode == "multilabel":
                    for c in range(n_c):
                        best_t, best_f1 = 0.5, -1.0
                        yt_c = Y_multi[:, c] > 0.5
                        for t in np.linspace(0.25, 0.75, 21):
                            yp_c = oof[:, c] >= t
                            tp = int((yt_c & yp_c).sum())
                            fp = int((~yt_c & yp_c).sum())
                            fn = int((yt_c & ~yp_c).sum())
                            f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
                            if f1 > best_f1:
                                best_f1, best_t = f1, float(t)
                        thresholds[c] = round(best_t, 3)

                fl, mu_f, sd_f = _fit_head(E, y_arr, Y_multi, "lin")
                fm, _, _ = _fit_head(E, y_arr, Y_multi, "mlp")
                ckpt_path = self.models_dir / meta["filename"]
                torch.save({
                    "backbone": meta["backbone"],
                    "pretrained": "webli" if mid == "siglip384" else None,
                    "mode": mode,
                    "classes": classes,
                    "thresholds": thresholds,
                    "mu": mu_f,
                    "sd": sd_f,
                    "linear_state": fl.state_dict(),
                    "mlp_state": fm.state_dict(),
                }, ckpt_path)

                step_done += 1
                with self._lock:
                    self._train_state["processed"] = step_done

            # Compute ensemble out-of-sample report
            if len(chosen) == 2 and "siglip384" in model_oof and "dinov2_large" in model_oof:
                ens_oof = 0.55 * model_oof["siglip384"] + 0.45 * model_oof["dinov2_large"]
            else:
                ens_oof = model_oof[chosen[0]]

            art_idx = classes.index(ART_CLASS)
            ens_thresholds = [0.5] * n_c
            if mode == "multilabel":
                for c in range(n_c):
                    best_t, best_f1 = 0.5, -1.0
                    yt_c = Y_multi[:, c] > 0.5
                    for t in np.linspace(0.25, 0.75, 21):
                        yp_c = ens_oof[:, c] >= t
                        tp = int((yt_c & yp_c).sum())
                        fp = int((~yt_c & yp_c).sum())
                        fn = int((yt_c & ~yp_c).sum())
                        f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
                        if f1 > best_f1:
                            best_f1, best_t = f1, float(t)
                    ens_thresholds[c] = round(best_t, 3)

            yp_top = ens_oof.argmax(1)
            top1_acc = float((yp_top == y_arr).mean())
            art_tp = int(((y_arr == art_idx) & (yp_top == art_idx)).sum())
            art_tot = int((y_arr == art_idx).sum())
            slop_caught = int(((y_arr != art_idx) & (yp_top != art_idx)).sum())
            slop_tot = int((y_arr != art_idx).sum())

            per_class: list[dict[str, Any]] = []
            for c in range(n_c):
                if mode == "multiclass":
                    yt_c = y_arr == c
                    yp_c = yp_top == c
                else:
                    yt_c = Y_multi[:, c] > 0.5
                    yp_c = ens_oof[:, c] >= ens_thresholds[c]
                tp = int((yt_c & yp_c).sum())
                fp = int((~yt_c & yp_c).sum())
                fn = int((yt_c & ~yp_c).sum())
                pr = tp / max(1, tp + fp)
                rc = tp / max(1, tp + fn)
                f1 = 2 * pr * rc / max(1e-9, pr + rc)
                per_class.append({
                    "category": classes[c],
                    "support": int(yt_c.sum()),
                    "precision": round(pr * 100.0, 1),
                    "recall": round(rc * 100.0, 1),
                    "f1": round(f1 * 100.0, 1),
                    "threshold": ens_thresholds[c],
                })

            report = {
                "mode": mode,
                "models": chosen,
                "total_images": len(paths),
                "classes": classes,
                "top1_accuracy_pct": round(top1_acc * 100.0, 1),
                "macro_f1_pct": round(float(np.mean([x["f1"] for x in per_class])), 1),
                "slop_caught": f"{slop_caught}/{slop_tot}",
                "slop_caught_pct": round(slop_caught / max(1, slop_tot) * 100.0, 1),
                "art_kept": f"{art_tp}/{art_tot}",
                "art_kept_pct": round(art_tp / max(1, art_tot) * 100.0, 1),
                "per_class": per_class,
                "finished_at": now_iso(),
            }
            self.training_file.parent.mkdir(parents=True, exist_ok=True)
            self.training_file.write_text(jdump(report), encoding="utf-8")

            with self._lock:
                self._train_state["status"] = "completed"
                self._train_state["finished_at"] = now_iso()
                self._train_state["stage"] = f"Completed ({mode}, Macro-F1 {report['macro_f1_pct']}%)"
            self.bus.publish("prefly_lab", self.status())
        except _LabCancelled:
            with self._lock:
                self._train_state["status"] = "cancelled"
                self._train_state["finished_at"] = now_iso()
                self._train_state["stage"] = "Stopped by user (checkpoints unchanged)"
            self.bus.publish("prefly_lab", self.status())
        except Exception as exc:
            with self._lock:
                self._train_state["status"] = "error"
                self._train_state["error"] = str(exc)[:300]
                self._train_state["stage"] = "Error"
            self.bus.publish("prefly_lab", self.status())
