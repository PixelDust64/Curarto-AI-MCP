"""Pre-Fly Slop Triage Engine for curator.

Runs 1 or 2 trained multi-class vision classifiers (SigLIP-384 and/or DINOv2-Large)
over active Library images, flags slop with its predicted category, and lets the
user quarantine selected slop images into:
  workspace/sandbox/prefly_by_category/<category>/
"""
from __future__ import annotations

import collections
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .concurrency import PRIORITY_BATCH, atomic_write_json
from .db import Database, jdump, jload, now_iso
from .events import EventBus
from .workspace import Workspace

PREFLY_MODELS: list[dict[str, Any]] = [
    {
        "id": "siglip384",
        "name": "SigLIP-384 (Vision-Language)",
        "filename": "slop_multiclass_siglip384.pt",
        "backbone": "ViT-B-16-SigLIP-384",
        "default_selected": True,
        "description": "Text-aligned semantic vision encoder (~35 img/s GPU). Strong on memes, screenshots, charts, and artwork.",
    },
    {
        "id": "dinov2_large",
        "name": "DINOv2-Large (Pure Vision)",
        "filename": "slop_multiclass_dinov2_large.pt",
        "backbone": "vit_large_patch14_dinov2.lvd142m",
        "default_selected": True,
        "description": "Self-supervised pure visual encoder (~21 img/s GPU). Ideal orthogonal tie-breaker paired with SigLIP-384.",
    },
]

ART_CLASS = "Realartworks"


class _PreFlyCancelled(Exception):
    """Raised internally when the user stops a running Pre-Fly scan."""


class PreFlyManager:
    def __init__(self, ws: Workspace, db: Database, bus: EventBus, settings: Any = None, concurrency: Any = None):
        self.ws = ws
        self.db = db
        self.bus = bus
        self.settings = settings
        self.concurrency = concurrency
        self._active_task_id: str | None = None
        self.models_dir = ws.p("models", "classification", "prefly")
        self.results_file = ws.p("state", "prefly_results.json")
        self.quarantine_root = ws.p("sandbox", "prefly_by_category")

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._undo_stack: list[dict[str, Any]] = []
        self._state: dict[str, Any] = {
            "status": "idle",  # idle | running | completed | error
            "models": [],
            "stage": "",
            "processed": 0,
            "total": 0,
            "started_at": None,
            "finished_at": None,
            "error": None,
        }
        self._load_cached_summary()

    def _load_cached_summary(self) -> None:
        if self.results_file.exists():
            data = jload(self.results_file.read_text(encoding="utf-8"), {})
            if isinstance(data, dict) and data.get("items") is not None:
                self._state["status"] = "completed"
                self._state["models"] = data.get("models") or []
                self._state["total"] = len(data.get("items") or [])
                self._state["processed"] = self._state["total"]
                self._state["finished_at"] = data.get("finished_at")

    def available_models(self) -> list[dict[str, Any]]:
        out = []
        for m in PREFLY_MODELS:
            ckpt = self.models_dir / m["filename"]
            out.append({
                **m,
                "checkpoint_path": str(ckpt),
                "available": ckpt.exists(),
                "size_mb": round(ckpt.stat().st_size / (1024 * 1024), 2) if ckpt.exists() else 0.0,
            })
        return out

    def default_batch_size(self) -> int:
        raw = self.settings.get("prefly.batch_size", 64) if self.settings else 64
        return max(8, min(512, int(raw or 64)))

    def status(self) -> dict[str, Any]:
        cached = self._read_results_file()
        items = cached.get("items") or []
        slop_items = [it for it in items if it.get("is_slop") or it.get("agreement") == "disagree"]
        by_cat = collections.Counter(it.get("predicted_category", "unknown") for it in slop_items)
        with self._lock:
            st = dict(self._state)
        return {
            **st,
            "default_batch_size": self.default_batch_size(),
            "available_models": self.available_models(),
            "quarantine_root": str(self.quarantine_root),
            "summary": {
                "total_scanned": len(items),
                "slop_flagged": len(slop_items),
                "consensus_slop": sum(1 for it in items if it.get("agreement") == "both_slop"),
                "disagree": sum(1 for it in items if it.get("agreement") == "disagree"),
                "clean_art": len(items) - len(slop_items),
                "by_category": dict(by_cat.most_common()),
            },
        }

    def _read_results_file(self) -> dict[str, Any]:
        if not self.results_file.exists():
            return {"models": [], "items": [], "finished_at": None}
        data = jload(self.results_file.read_text(encoding="utf-8"), {})
        return data if isinstance(data, dict) else {"models": [], "items": [], "finished_at": None}

    def _write_results_file(self, data: dict[str, Any]) -> None:
        atomic_write_json(self.results_file, data)

    def get_results(
        self,
        *,
        category: str | None = None,
        filter_mode: str = "slop",  # slop | consensus_slop | disagree | all
        eval_split: str | None = None,  # calibration | blind_holdout | all_eval
        limit: int = 300,
        offset: int = 0,
    ) -> dict[str, Any]:
        cached = self._read_results_file()
        items: list[dict[str, Any]] = list(cached.get("items") or [])

        if eval_split and eval_split != "none":
            wheres_gt = ["1=1"]
            params_gt: list[Any] = []
            if eval_split in ("calibration", "blind_holdout"):
                wheres_gt.append("split = ?")
                params_gt.append(eval_split)
            gt_rows = self.db.query(
                f"SELECT cluster_id, canonical_key, split, stratum, labeled_at FROM eval_ground_truth WHERE {' AND '.join(wheres_gt)}",
                params_gt,
            )
            by_key = {str(r["canonical_key"]): r for r in gt_rows}
            matched: list[dict[str, Any]] = []
            for it in items:
                p_str = str(it.get("path") or "")
                # Match by sandbox relative key or filename
                rel_match = next((k for k in by_key if p_str.endswith(k)), None)
                if rel_match:
                    gt_info = by_key[rel_match]
                    matched.append({**it, "eval_cluster": gt_info})
            items = matched
        else:
            if filter_mode == "slop":
                items = [it for it in items if it.get("is_slop") or it.get("agreement") == "disagree"]
            elif filter_mode == "consensus_slop":
                items = [it for it in items if it.get("agreement") in ("both_slop", "single_slop")]
            elif filter_mode == "disagree":
                items = [it for it in items if it.get("agreement") == "disagree"]

        if category and category != "all":
            items = [it for it in items if it.get("predicted_category") == category]

        # Sort highest slop confidence first
        items.sort(key=lambda x: (x.get("agreement") != "both_slop", x.get("p_art", 0.5)))
        total = len(items)
        page = items[offset : offset + limit]
        return {
            "total": total,
            "models": cached.get("models") or [],
            "eval_split": eval_split or "none",
            "items": page,
        }

    def start_scan(
        self,
        *,
        models: list[str] | None = None,
        platform: str | None = None,
        author: str | None = None,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        avail = {m["id"]: m for m in self.available_models() if m["available"]}
        chosen = [m for m in (models or ["siglip384", "dinov2_large"]) if m in avail]
        if not chosen:
            raise ValueError("No valid trained Pre-Fly checkpoints available. Check workspace/models/classification/prefly/.")

        bs = max(8, min(512, int(batch_size or self.default_batch_size())))
        with self._lock:
            if self._state["status"] == "running":
                return self.status()
            self._cancel_event.clear()
            self._state = {
                "status": "running",
                "models": chosen,
                "batch_size": bs,
                "stage": f"Loading Library images (batch_size={bs})...",
                "processed": 0,
                "total": 0,
                "started_at": now_iso(),
                "finished_at": None,
                "error": None,
            }
        self.bus.publish("prefly", self.status())

        t = threading.Thread(
            target=self._run_worker,
            args=(chosen, platform, author, bs),
            name="curator-prefly",
            daemon=True,
        )
        t.start()
        return self.status()

    def stop_scan(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                self._cancel_event.set()
                self._state["stage"] = "Stopping Pre-Fly scan..."
        self.bus.publish("prefly", self.status())
        return self.status()

    def _run_worker(self, chosen: list[str], platform: str | None, author: str | None, batch_size: int = 64) -> None:
        task_id: str | None = None
        if self.concurrency is not None:
            tinfo, _ = self.concurrency.register_external_task(
                kind="prefly_scan",
                resource_class="gpu",
                source="ui",
                priority=PRIORITY_BATCH,
                idempotency_key=f"prefly_scan:{platform or '*'}:{author or '*'}",
                payload={"models": chosen, "platform": platform, "author": author, "batch_size": batch_size},
                stage=f"Loading Library images (batch_size={batch_size})...",
            )
            task_id = tinfo.get("id")
            self._active_task_id = task_id
        try:
            wheres = ["a.status = 'active'", "a.media_type = 'image'"]
            params: list[Any] = []
            if platform:
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
                params.append(platform)
            if author:
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author LIKE ?)")
                params.append(f"%{author}%")

            rows = self.db.query(
                f"""
                SELECT a.id, a.path, a.width, a.height,
                  (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
                  (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author
                FROM assets a
                WHERE {' AND '.join(wheres)}
                ORDER BY a.id DESC
                """,
                params,
            )
            valid_rows = [r for r in rows if Path(r["path"]).is_file()]
            total = len(valid_rows)
            with self._lock:
                self._state["total"] = total
                self._state["stage"] = f"Running {len(chosen)} model(s) on {total} images..."
            self.bus.publish("prefly", self.status())

            if total == 0:
                self._write_results_file({"models": chosen, "items": [], "finished_at": now_iso()})
                with self._lock:
                    self._state["status"] = "completed"
                    self._state["finished_at"] = now_iso()
                    self._state["stage"] = "Completed (0 images)"
                self.bus.publish("prefly", self.status())
                return

            paths = [Path(r["path"]) for r in valid_rows]
            per_model_probs: dict[str, Any] = {}
            classes_ref: list[str] = []
            mode_ref = "multiclass"
            thresholds_ref: list[float] = []

            for m_idx, mid in enumerate(chosen):
                with self._lock:
                    self._state["stage"] = f"Running {mid} ({m_idx + 1}/{len(chosen)}, bs={batch_size})..."
                self.bus.publish("prefly", self.status())
                if self.concurrency is not None and task_id:
                    self.concurrency.update_task_progress(
                        task_id,
                        progress=round(m_idx / max(1, len(chosen)), 3),
                        stage=f"Running {mid} ({m_idx + 1}/{len(chosen)}, bs={batch_size})...",
                    )
                if self.concurrency is not None:
                    with self.concurrency.gpu.lease(
                        owner_kind=f"prefly:{mid}",
                        vram_mb=4096,
                        device="cuda:0",
                        priority=PRIORITY_BATCH,
                        source="ui",
                        owner_task_id=task_id,
                        ttl_sec=600.0,
                        timeout_sec=120.0,
                    ):
                        classes_m, probs_m, mode_m, thr_m = self._infer_model(mid, paths, m_idx, len(chosen), batch_size)
                else:
                    classes_m, probs_m, mode_m, thr_m = self._infer_model(mid, paths, m_idx, len(chosen), batch_size)
                classes_ref = classes_m
                mode_ref = mode_m
                thresholds_ref = thr_m
                per_model_probs[mid] = probs_m

            # Combine predictions
            art_idx = classes_ref.index(ART_CLASS) if ART_CLASS in classes_ref else 0
            if not thresholds_ref or len(thresholds_ref) != len(classes_ref):
                thresholds_ref = [0.5] * len(classes_ref)
            results: list[dict[str, Any]] = []
            for i, row in enumerate(valid_rows):
                if len(chosen) == 2 and "siglip384" in per_model_probs and "dinov2_large" in per_model_probs:
                    p_comb = 0.55 * per_model_probs["siglip384"][i] + 0.45 * per_model_probs["dinov2_large"][i]
                    a1 = (
                        float(per_model_probs["siglip384"][i][art_idx]) >= thresholds_ref[art_idx]
                        if mode_ref == "multilabel"
                        else int(per_model_probs["siglip384"][i].argmax()) == art_idx
                    )
                    a2 = (
                        float(per_model_probs["dinov2_large"][i][art_idx]) >= thresholds_ref[art_idx]
                        if mode_ref == "multilabel"
                        else int(per_model_probs["dinov2_large"][i].argmax()) == art_idx
                    )
                    if a1 and a2:
                        agreement = "both_art"
                    elif (not a1) and (not a2):
                        agreement = "both_slop"
                    else:
                        agreement = "disagree"
                else:
                    p_comb = per_model_probs[chosen[0]][i]
                    is_a = (
                        float(p_comb[art_idx]) >= thresholds_ref[art_idx]
                        if mode_ref == "multilabel"
                        else int(p_comb.argmax()) == art_idx
                    )
                    agreement = "single_art" if is_a else "single_slop"

                ranked = sorted(
                    [{"category": classes_ref[j], "score": round(float(p_comb[j]), 4)} for j in range(len(classes_ref))],
                    key=lambda x: x["score"],
                    reverse=True,
                )
                active_labels = (
                    [classes_ref[j] for j in range(len(classes_ref)) if float(p_comb[j]) >= thresholds_ref[j]]
                    if mode_ref == "multilabel"
                    else [ranked[0]["category"]]
                )
                if not active_labels:
                    active_labels = [ranked[0]["category"]]

                pred_i = int(p_comb.argmax())
                pred_cat = classes_ref[pred_i]
                has_art = ART_CLASS in active_labels if mode_ref == "multilabel" else (pred_cat == ART_CLASS)
                has_slop = any(lbl != ART_CLASS for lbl in active_labels)
                is_hybrid = has_art and has_slop
                is_slop = (not has_art) or is_hybrid
                if (agreement == "disagree" or is_hybrid) and pred_cat == ART_CLASS:
                    slop_scores = [(float(p_comb[j]), classes_ref[j]) for j in range(len(classes_ref)) if j != art_idx]
                    pred_cat = max(slop_scores)[1] if slop_scores else pred_cat

                per_m_detail = {}
                for mid in chosen:
                    pm = per_model_probs[mid][i]
                    pi = int(pm.argmax())
                    per_m_detail[mid] = {
                        "category": classes_ref[pi],
                        "confidence": round(float(pm[pi]), 4),
                        "p_art": round(float(pm[art_idx]), 4),
                    }

                results.append({
                    "asset_id": int(row["id"]),
                    "filename": Path(row["path"]).name,
                    "path": str(row["path"]),
                    "platform": row.get("platform") or "",
                    "author": row.get("author") or "",
                    "width": row.get("width"),
                    "height": row.get("height"),
                    "mode": mode_ref,
                    "predicted_category": pred_cat,
                    "active_labels": active_labels,
                    "ranked_categories": ranked[:4],
                    "is_hybrid": is_hybrid,
                    "is_slop": is_slop,
                    "agreement": agreement,
                    "p_art": round(float(p_comb[art_idx]), 4),
                    "confidence": round(float(p_comb[pred_i]), 4),
                    "per_model": per_m_detail,
                })

            finished = now_iso()
            self._write_results_file({"models": chosen, "items": results, "finished_at": finished})
            with self._lock:
                self._state["status"] = "completed"
                self._state["processed"] = total
                self._state["finished_at"] = finished
                self._state["stage"] = "Completed"
            self.bus.publish("prefly", self.status())
            if self.concurrency is not None and task_id:
                self.concurrency.finish_external_task(
                    task_id,
                    status="completed",
                    result={"total": total, "models": chosen},
                    stage="Completed",
                )
        except _PreFlyCancelled:
            with self._lock:
                self._state["status"] = "cancelled"
                self._state["finished_at"] = now_iso()
                self._state["stage"] = "Stopped by user"
            self.bus.publish("prefly", self.status())
            if self.concurrency is not None and task_id:
                self.concurrency.finish_external_task(task_id, status="cancelled", stage="Stopped by user")
        except Exception as exc:
            with self._lock:
                self._state["status"] = "error"
                self._state["error"] = str(exc)[:400]
                self._state["stage"] = "Error"
            self.bus.publish("prefly", self.status())
            if self.concurrency is not None and task_id:
                self.concurrency.finish_external_task(task_id, status="failed", error=str(exc)[:400], stage="Error")
        finally:
            self._active_task_id = None

    def _infer_model(self, model_id: str, paths: list[Path], m_idx: int, total_models: int, batch_size: int = 64) -> tuple[list[str], Any, str, list[float]]:
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from PIL import Image, ImageOps

        meta = next(m for m in PREFLY_MODELS if m["id"] == model_id)
        ckpt_path = self.models_dir / meta["filename"]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        classes: list[str] = list(ckpt["classes"])
        n_c = len(classes)
        mu, sd = ckpt["mu"], ckpt["sd"]

        lin = nn.Linear(mu.shape[1], n_c)
        lin.load_state_dict(ckpt["linear_state"])
        lin.eval()

        mlp = nn.Sequential(
            nn.Linear(mu.shape[1], 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, n_c),
        )
        mlp.load_state_dict(ckpt["mlp_state"])
        mlp.eval()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if model_id == "siglip384":
            import open_clip  # type: ignore

            backbone, _, transform = open_clip.create_model_and_transforms(ckpt["backbone"], pretrained=ckpt.get("pretrained", "webli"))
            backbone = backbone.to(device).eval()
            encode_fn = backbone.encode_image
        else:
            import timm  # type: ignore

            backbone = timm.create_model(ckpt["backbone"], pretrained=True, num_classes=0)
            cfg = timm.data.resolve_model_data_config(backbone)
            transform = timm.data.create_transform(**cfg, is_training=False)
            backbone = backbone.to(device).eval()
            encode_fn = backbone

        from concurrent.futures import ThreadPoolExecutor

        embs = []
        bs = max(8, min(512, int(batch_size or 64)))
        n_total = len(paths)
        amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        def _load_one(p: Path):
            try:
                with Image.open(p) as im:
                    return transform(ImageOps.exif_transpose(im).convert("RGB"))
            except Exception:
                return transform(Image.new("RGB", (384, 384), (0, 0, 0)))

        try:
            with ThreadPoolExecutor(max_workers=4) as decode_pool:
                for i in range(0, n_total, bs):
                    if self._cancel_event.is_set():
                        raise _PreFlyCancelled()
                    chunk = paths[i : i + bs]
                    batch = list(decode_pool.map(_load_one, chunk))
                    x = torch.stack(batch).to(device, non_blocking=(device == "cuda"))
                    with torch.no_grad(), torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
                        e = encode_fn(x)
                        e = e / e.norm(dim=-1, keepdim=True)
                    embs.append(e.float().cpu().numpy())

                    done_overall = int(((m_idx * n_total) + min(n_total, i + bs)) / total_models)
                    with self._lock:
                        self._state["processed"] = done_overall
                    self.bus.publish("prefly", {"status": "running", "processed": done_overall, "total": n_total})
        finally:
            del backbone
            if device == "cuda":
                torch.cuda.empty_cache()

        E = np.vstack(embs)
        X_t = torch.tensor((E - mu) / sd, dtype=torch.float32)
        mode = str(ckpt.get("mode") or "multiclass").lower()
        thresholds = [float(x) for x in (ckpt.get("thresholds") or ([0.5] * n_c))]
        with torch.no_grad():
            z1 = lin(X_t)
            z2 = mlp(X_t)
            if mode == "multilabel":
                p_lin = torch.sigmoid(z1).numpy()
                p_mlp = torch.sigmoid(z2).numpy()
            else:
                p_lin = F.softmax(z1, dim=-1).numpy()
                p_mlp = F.softmax(z2, dim=-1).numpy()
        return classes, (0.45 * p_lin + 0.55 * p_mlp), mode, thresholds

    def quarantine_assets(
        self,
        asset_ids: list[int],
        category_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        overrides = category_overrides or {}
        cached = self._read_results_file()
        by_id = {int(it["asset_id"]): it for it in (cached.get("items") or [])}

        moved: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        quarantined_set: set[int] = set()
        undo_entries: list[dict[str, Any]] = []

        for aid in asset_ids:
            row = self.db.one("SELECT id, sha256, path, status FROM assets WHERE id=?", (int(aid),))
            if not row:
                errors.append({"asset_id": aid, "error": "Asset not found"})
                continue
            src = Path(row["path"])
            item_info = by_id.get(int(aid)) or {}
            cat = str(overrides.get(str(aid)) or item_info.get("predicted_category") or "uncategorized_slop").strip()
            cat = "".join(c if (c.isalnum() or c in "-_") else "_" for c in cat) or "uncategorized_slop"

            dst_dir = self.quarantine_root / cat
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / src.name
            if dst.exists():
                dst = dst_dir / f"{src.stem}_{aid}{src.suffix}"

            try:
                moved_sidecars: list[tuple[str, str]] = []
                if src.exists():
                    shutil.move(str(src), str(dst))
                    for ext in (".txt", ".json"):
                        sc = src.with_suffix(ext)
                        if sc.exists():
                            sc_dst = dst.with_suffix(ext)
                            shutil.move(str(sc), str(sc_dst))
                            moved_sidecars.append((str(sc), str(sc_dst)))
                self.db.execute(
                    "UPDATE assets SET status='quarantined', path=? WHERE id=?",
                    (str(dst), int(aid)),
                )
                self.db.execute(
                    "UPDATE seen_assets SET status='quarantined', last_path=?, updated_at=? WHERE sha256=?",
                    (str(dst), now_iso(), str(row["sha256"])),
                )
                quarantined_set.add(int(aid))
                undo_entries.append({
                    "asset_id": int(aid),
                    "orig_path": str(src),
                    "dst_path": str(dst),
                    "sidecars": moved_sidecars,
                    "item_snapshot": item_info,
                })
                moved.append({"asset_id": int(aid), "category": cat, "destination": str(dst)})
            except Exception as exc:
                errors.append({"asset_id": int(aid), "error": str(exc)[:200]})

        # Remove quarantined assets from cached Pre-Fly results
        if quarantined_set and cached.get("items"):
            cached["items"] = [it for it in cached["items"] if int(it["asset_id"]) not in quarantined_set]
            self._write_results_file(cached)
        if undo_entries:
            with self._lock:
                self._undo_stack.append({"kind": "quarantine", "entries": undo_entries})
                self._undo_stack = self._undo_stack[-20:]

        self.bus.publish("prefly", self.status())
        self.bus.publish("assets_ingested", {"quarantined": len(moved)})
        return {
            "moved_count": len(moved),
            "error_count": len(errors),
            "quarantine_root": str(self.quarantine_root),
            "moved": moved,
            "errors": errors,
        }

    def mark_not_slop(self, asset_ids: list[int]) -> dict[str, Any]:
        """Keep original files in active Library, copy them to sandbox/prefly_by_category/Realartworks/
        as hard-case positives for future retraining, and dismiss them from the Flagged Slop list.
        """
        cached = self._read_results_file()
        real_dir = self.quarantine_root / ART_CLASS
        real_dir.mkdir(parents=True, exist_ok=True)

        copied: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        rescued_set: set[int] = set()
        by_id = {int(it["asset_id"]): dict(it) for it in (cached.get("items") or [])}
        undo_entries: list[dict[str, Any]] = []

        for aid in asset_ids:
            row = self.db.one("SELECT id, sha256, path, status FROM assets WHERE id=?", (int(aid),))
            if not row:
                errors.append({"asset_id": aid, "error": "Asset not found"})
                continue
            src = Path(row["path"])
            if not src.exists():
                errors.append({"asset_id": aid, "error": "Source file missing on disk"})
                continue
            dst = real_dir / src.name
            if dst.exists():
                dst = real_dir / f"{src.stem}_{aid}{src.suffix}"
            try:
                shutil.copy2(str(src), str(dst))
                rescued_set.add(int(aid))
                undo_entries.append({
                    "asset_id": int(aid),
                    "copy_path": str(dst),
                    "item_snapshot": by_id.get(int(aid)) or {},
                })
                copied.append({"asset_id": int(aid), "copy_path": str(dst)})
            except Exception as exc:
                errors.append({"asset_id": int(aid), "error": str(exc)[:200]})

        if rescued_set and cached.get("items"):
            for it in cached["items"]:
                if int(it["asset_id"]) in rescued_set:
                    it["is_slop"] = False
                    it["predicted_category"] = ART_CLASS
                    it["agreement"] = "human_art"
                    it["p_art"] = 1.0
            self._write_results_file(cached)
        if undo_entries:
            with self._lock:
                self._undo_stack.append({"kind": "mark_art", "entries": undo_entries})
                self._undo_stack = self._undo_stack[-20:]

        self.bus.publish("prefly", self.status())
        return {
            "copied_count": len(copied),
            "error_count": len(errors),
            "destination_dir": str(real_dir),
            "copied": copied,
            "errors": errors,
        }

    def undo_last_action(self) -> dict[str, Any]:
        with self._lock:
            if not self._undo_stack:
                return {"ok": False, "reverted": 0, "message": "Nothing to undo."}
            action = self._undo_stack.pop()

        kind = action["kind"]
        entries = action["entries"]
        cached = self._read_results_file()
        items = list(cached.get("items") or [])
        reverted = 0

        if kind == "quarantine":
            existing_ids = {int(it["asset_id"]) for it in items}
            for ent in entries:
                aid = int(ent["asset_id"])
                orig = Path(ent["orig_path"])
                dst = Path(ent["dst_path"])
                if dst.exists():
                    orig.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst), str(orig))
                for sc_orig, sc_dst in ent.get("sidecars") or []:
                    if Path(sc_dst).exists():
                        shutil.move(sc_dst, sc_orig)
                self.db.execute("UPDATE assets SET status='active', path=? WHERE id=?", (str(orig), aid))
                snap = ent.get("item_snapshot")
                if snap and aid not in existing_ids:
                    items.append(snap)
                    existing_ids.add(aid)
                reverted += 1
            cached["items"] = items
            self._write_results_file(cached)
            self.bus.publish("prefly", self.status())
            self.bus.publish("assets_ingested", {"restored": reverted})
            return {"ok": True, "kind": kind, "reverted": reverted, "message": f"Restored {reverted} image(s) back to Library."}

        if kind == "mark_art":
            snaps = {int(ent["asset_id"]): ent.get("item_snapshot") for ent in entries}
            for ent in entries:
                cp = Path(ent["copy_path"])
                if cp.exists():
                    cp.unlink()
                reverted += 1
            for i, it in enumerate(items):
                aid = int(it["asset_id"])
                if aid in snaps and snaps[aid]:
                    items[i] = snaps[aid]
            cached["items"] = items
            self._write_results_file(cached)
            self.bus.publish("prefly", self.status())
            return {"ok": True, "kind": kind, "reverted": reverted, "message": f"Reverted {reverted} Not-Slop mark(s)."}

        return {"ok": False, "reverted": 0, "message": "Unknown undo action."}
