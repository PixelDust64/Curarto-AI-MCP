"""Configurable, idempotent, agent-ready Dataset Processing Pipeline.

Supports two built-in presets (customizable via JSON/YAML):
  - `cost_optimal`:  dedup -> classify_axes -> watermark (approved only) -> tagger -> hf_export
  - `high_recall`:   classify_axes -> watermark (manual_if_flagged gate) -> tagger -> hf_export

Tracks per-asset state in `asset_stage_state` (`pending | done | failed | needs_review | skipped`)
for safe retries and human-in-the-loop review without re-processing completed items.
"""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path
from typing import Any

from .aliases import AliasManager
from .classifier_axes import DATASET_PROFILES, map_axes
from .db import Database, jdump, jload, now_iso
from .dedup import find_duplicates_3level
from .events import EventBus
from .prefly import PreFlyManager
from .watermark_qa import WatermarkQAManager
from .workspace import Workspace

PIPELINE_PRESETS: dict[str, dict[str, Any]] = {
    "cost_optimal": {
        "label": "Cost-Optimal Funnel (Large Scale / Filter First)",
        "description": "Deduplicates and filters slop/non-relevant images BEFORE running watermark removal and tagging.",
        "dataset_profile": "illustration_2d",
        "stages": [
            {"id": "dedup", "enabled": True, "gate": "auto", "params": {"phash_max_dist": 6, "ssim_confirm_threshold": 0.85}},
            {"id": "classify", "enabled": True, "gate": "auto", "params": {"uncertain_below": 0.55}},
            {"id": "watermark", "enabled": True, "gate": "auto", "params": {"conf": 0.15, "pad": 22, "max_area_ratio": 0.25}},
            {"id": "tagger", "enabled": True, "gate": "auto", "params": {"skip_existing": True}},
            {"id": "hf_export", "enabled": False, "gate": "auto", "params": {"repo_id": "", "private": True}},
        ],
    },
    "high_recall": {
        "label": "High-Recall Curation (Artist Focus / Human-in-the-Loop)",
        "description": "Preserves borderline works, flags large/uncertain watermarks for manual QA, and tags after cleaning.",
        "dataset_profile": "illustration_2d",
        "stages": [
            {"id": "dedup", "enabled": False, "gate": "auto", "params": {"phash_max_dist": 6}},
            {"id": "classify", "enabled": True, "gate": "manual_if_uncertain", "params": {"uncertain_below": 0.65}},
            {"id": "watermark", "enabled": True, "gate": "manual_if_flagged", "params": {"conf": 0.15, "pad": 24, "max_area_ratio": 0.15}},
            {"id": "tagger", "enabled": True, "gate": "auto", "params": {"skip_existing": True}},
            {"id": "hf_export", "enabled": False, "gate": "manual_review", "params": {"repo_id": "", "private": True}},
        ],
    },
}


def _params_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


class PipelineManager:
    def __init__(
        self,
        *,
        ws: Workspace,
        db: Database,
        bus: EventBus,
        aliases: AliasManager,
        prefly: PreFlyManager,
        watermark_qa: WatermarkQAManager,
    ):
        self.ws = ws
        self.db = db
        self.bus = bus
        self.aliases = aliases
        self.prefly = prefly
        self.watermark_qa = watermark_qa
        self._lock = threading.Lock()

    def get_presets(self) -> dict[str, Any]:
        return {"presets": PIPELINE_PRESETS, "profiles": list(DATASET_PROFILES.keys())}

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM pipeline_runs ORDER BY created_at DESC LIMIT ?", (int(limit),))
        for r in rows:
            r["config"] = jload(r.get("config_json"), {})
        return rows

    def get_run(self, run_id: str) -> dict[str, Any]:
        r = self.db.one("SELECT * FROM pipeline_runs WHERE id=?", (run_id,))
        if not r:
            raise KeyError(f"Pipeline run '{run_id}' not found")
        r["config"] = jload(r.get("config_json"), {})
        r["stage_counts"] = self.db.query(
            "SELECT stage_id, status, COUNT(*) AS n FROM asset_stage_state GROUP BY stage_id, status"
        )
        return r

    def start_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        preset_id = str(payload.get("preset") or "cost_optimal")
        base_cfg = json.loads(json.dumps(PIPELINE_PRESETS.get(preset_id, PIPELINE_PRESETS["cost_optimal"])))
        if payload.get("dataset_profile"):
            base_cfg["dataset_profile"] = str(payload["dataset_profile"])
        if isinstance(payload.get("stages"), list):
            base_cfg["stages"] = payload["stages"]
        filters = payload.get("filters") or {}
        base_cfg["filters"] = filters

        run_id = f"pl_{uuid.uuid4().hex[:10]}"
        now = now_iso()
        self.db.execute(
            """
            INSERT INTO pipeline_runs(id, preset, config_json, status, total, done, failed, needs_review, created_at, updated_at)
            VALUES (?, ?, ?, 'running', 0, 0, 0, 0, ?, ?)
            """,
            (run_id, preset_id, jdump(base_cfg), now, now),
        )
        t = threading.Thread(target=self._execute_run, args=(run_id, base_cfg), daemon=True)
        t.start()
        return self.get_run(run_id)

    def _select_assets(self, filters: dict[str, Any]) -> list[dict[str, Any]]:
        wheres = ["a.status = 'active'", "a.media_type = 'image'"]
        params: list[Any] = []
        if filters.get("author"):
            group = self.aliases.resolve_author_group(str(filters["author"]))
            ph = ",".join("?" for _ in group)
            wheres.append(f"EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author IN ({ph}))")
            params.extend(group)
        if filters.get("subset_name"):
            wheres.append("a.subset_name = ?")
            params.append(str(filters["subset_name"]))
        if filters.get("platform"):
            wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
            params.append(str(filters["platform"]))
        limit = int(filters.get("limit") or 500)
        return self.db.query(
            f"SELECT a.* FROM assets a WHERE {' AND '.join(wheres)} ORDER BY a.id ASC LIMIT ?",
            [*params, limit],
        )

    def _set_stage(
        self,
        asset_id: int,
        stage_id: str,
        status: str,
        *,
        phash_str: str = "",
        output_path: str | None = None,
        meta: dict[str, Any] | None = None,
        error: str | None = None,
        inc_retry: bool = False,
    ) -> None:
        now = now_iso()
        existing = self.db.one(
            "SELECT retries FROM asset_stage_state WHERE asset_id=? AND stage_id=?",
            (asset_id, stage_id),
        )
        retries = int((existing or {}).get("retries") or 0) + (1 if inc_retry else 0)
        self.db.execute(
            """
            INSERT INTO asset_stage_state(asset_id, stage_id, status, params_hash, output_path, meta_json, error, retries, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(asset_id, stage_id) DO UPDATE SET
              status=excluded.status,
              params_hash=excluded.params_hash,
              output_path=COALESCE(excluded.output_path, asset_stage_state.output_path),
              meta_json=COALESCE(excluded.meta_json, asset_stage_state.meta_json),
              error=excluded.error,
              retries=excluded.retries,
              updated_at=excluded.updated_at
            """,
            (asset_id, stage_id, status, phash_str, output_path, jdump(meta) if meta else None, error, retries, now),
        )

    def _execute_run(self, run_id: str, cfg: dict[str, Any]) -> None:
        try:
            assets = self._select_assets(cfg.get("filters") or {})
            self.db.execute(
                "UPDATE pipeline_runs SET total=?, updated_at=? WHERE id=?",
                (len(assets), now_iso(), run_id),
            )
            profile = str(cfg.get("dataset_profile") or "illustration_2d")
            stages = cfg.get("stages") or []

            active_ids = {int(a["id"]) for a in assets}
            done_cnt = 0
            fail_cnt = 0
            rev_cnt = 0

            for st in stages:
                if not st.get("enabled", True):
                    continue
                sid = str(st["id"])
                params = st.get("params") or {}
                gate = str(st.get("gate") or "auto")
                ph = _params_hash({"sid": sid, "profile": profile, **params})

                stage_assets = [a for a in assets if int(a["id"]) in active_ids]
                if not stage_assets:
                    break

                if sid == "dedup":
                    res = find_duplicates_3level(
                        stage_assets,
                        phash_max_dist=int(params.get("phash_max_dist", 6)),
                        ssim_confirm_threshold=float(params.get("ssim_confirm_threshold", 0.85)),
                    )
                    dup_ids = {int(d["asset_b"]) for d in res["confirmed_duplicates"]}
                    for a in stage_assets:
                        aid = int(a["id"])
                        if aid in dup_ids:
                            self._set_stage(aid, sid, "skipped", phash_str=ph, meta={"reason": "confirmed_duplicate"})
                            active_ids.discard(aid)
                        else:
                            self._set_stage(aid, sid, "done", phash_str=ph)

                elif sid == "classify":
                    cached = self.prefly._read_results_file()
                    by_id = {int(it["asset_id"]): it for it in (cached.get("items") or [])}
                    uncertain_below = float(params.get("uncertain_below", 0.55))
                    for a in stage_assets:
                        aid = int(a["id"])
                        prev = self.db.one(
                            "SELECT status, params_hash FROM asset_stage_state WHERE asset_id=? AND stage_id=?",
                            (aid, sid),
                        )
                        if prev and prev["status"] == "done" and prev["params_hash"] == ph:
                            cinfo = self.db.one("SELECT dataset_relevance FROM asset_classifications WHERE asset_id=?", (aid,))
                            if cinfo and cinfo["dataset_relevance"] == "Não relevante":
                                active_ids.discard(aid)
                            continue
                        it = by_id.get(aid) or {}
                        ranked = it.get("ranked_categories") or []
                        active_labels = it.get("active_labels") or []
                        if ranked and isinstance(ranked, list):
                            top = ranked[0]
                            raw_cat = str(top.get("category") or it.get("predicted_category") or "Realartworks")
                            conf = float(top.get("prob") or 0.9)
                        else:
                            raw_cat = str(it.get("predicted_category") or "Realartworks")
                            conf = float((it.get("art_prob") if raw_cat == "Realartworks" else it.get("slop_prob")) or 0.9)
                        mapped = map_axes(raw_cat, confidence=conf, profile=profile, uncertain_below=uncertain_below)
                        # Preserve multilabel preference: if Realartworks is in active_labels alongside another tag,
                        # mark as 'Potencialmente relevante' instead of discarding as 'Não relevante'
                        if (
                            mapped["dataset_relevance"] == "Não relevante"
                            and "Realartworks" in active_labels
                            and profile in ("illustration_2d", "mixed_multimodal")
                        ):
                            mapped["dataset_relevance"] = "Potencialmente relevante"
                        mapped["ranked_categories"] = ranked[:4]
                        mapped["active_labels"] = active_labels
                        self.db.execute(
                            """
                            INSERT INTO asset_classifications(asset_id, visual_category, dataset_relevance, confidence, source, reason, updated_at)
                            VALUES (?, ?, ?, ?, 'pipeline', ?, ?)
                            ON CONFLICT(asset_id) DO UPDATE SET
                              visual_category=excluded.visual_category,
                              dataset_relevance=excluded.dataset_relevance,
                              confidence=excluded.confidence,
                              source=excluded.source,
                              updated_at=excluded.updated_at
                            """,
                            (aid, mapped["visual_category"], mapped["dataset_relevance"], mapped["confidence"], raw_cat, now_iso()),
                        )
                        if mapped["dataset_relevance"] == "Não relevante":
                            self._set_stage(aid, sid, "done", phash_str=ph, meta=mapped)
                            active_ids.discard(aid)
                        elif mapped["dataset_relevance"] == "Incerto" and gate == "manual_if_uncertain":
                            self._set_stage(aid, sid, "needs_review", phash_str=ph, meta=mapped)
                            active_ids.discard(aid)
                            rev_cnt += 1
                        else:
                            self._set_stage(aid, sid, "done", phash_str=ph, meta=mapped)

                elif sid == "watermark":
                    conf = float(params.get("conf", 0.15))
                    pad = int(params.get("pad", 22))
                    max_area = float(params.get("max_area_ratio", 0.25))
                    out_dir = self.ws.p("sandbox", "pipeline", run_id, "cleaned")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for a in stage_assets:
                        aid = int(a["id"])
                        prev = self.db.one(
                            "SELECT status, params_hash FROM asset_stage_state WHERE asset_id=? AND stage_id=?",
                            (aid, sid),
                        )
                        if prev and prev["status"] == "done" and prev["params_hash"] == ph:
                            continue
                        try:
                            preview = self.watermark_qa.run_preview(paths=[a["path"]], limit=1, conf=conf, pad=pad)
                            item_res = (preview.get("items") or [None])[0]
                            if not item_res:
                                self._set_stage(aid, sid, "failed", phash_str=ph, error="No preview output", inc_retry=True)
                                fail_cnt += 1
                                continue
                            w = max(1, int(item_res["width"]))
                            h = max(1, int(item_res["height"]))
                            area_ratio = sum(
                                max(0, b["xyxy"][2] - b["xyxy"][0]) * max(0, b["xyxy"][3] - b["xyxy"][1])
                                for b in item_res.get("boxes") or []
                            ) / float(w * h)
                            if gate == "manual_if_flagged" and area_ratio > max_area:
                                self._set_stage(
                                    aid, sid, "needs_review", phash_str=ph,
                                    output_path=item_res["cleaned_url"],
                                    meta={"area_ratio": round(area_ratio, 4), "boxes": item_res["boxes"]},
                                )
                                rev_cnt += 1
                            else:
                                self._set_stage(
                                    aid, sid, "done", phash_str=ph,
                                    output_path=item_res["cleaned_url"],
                                    meta={"boxes_count": len(item_res.get("boxes") or [])},
                                )
                                done_cnt += 1
                        except Exception as exc:
                            self._set_stage(aid, sid, "failed", phash_str=ph, error=str(exc)[:240], inc_retry=True)
                            fail_cnt += 1

                elif sid == "tagger":
                    for a in stage_assets:
                        aid = int(a["id"])
                        p = Path(str(a["path"]))
                        if p.with_suffix(".txt").is_file():
                            self._set_stage(aid, sid, "done", phash_str=ph, output_path=str(p.with_suffix(".txt")))

                elif sid == "hf_export":
                    repo_id = str(params.get("repo_id") or "").strip()
                    if repo_id and gate != "manual_review":
                        self.export_to_hf(
                            repo_id=repo_id,
                            asset_ids=sorted(active_ids),
                            private=bool(params.get("private", True)),
                        )
                    for aid in active_ids:
                        status_val = "needs_review" if gate == "manual_review" else "done"
                        self._set_stage(aid, sid, status_val, phash_str=ph)

            self.db.execute(
                "UPDATE pipeline_runs SET status='completed', done=?, failed=?, needs_review=?, updated_at=? WHERE id=?",
                (done_cnt, fail_cnt, rev_cnt, now_iso(), run_id),
            )
            self.bus.publish("pipeline", self.get_run(run_id))
        except Exception as exc:
            self.db.execute(
                "UPDATE pipeline_runs SET status='error', error=?, updated_at=? WHERE id=?",
                (str(exc)[:300], now_iso(), run_id),
            )
            self.bus.publish("pipeline", self.get_run(run_id))

    def approve_review(self, asset_ids: list[int], stage_id: str) -> dict[str, Any]:
        now = now_iso()
        updated = 0
        for aid in asset_ids:
            res = self.db.execute(
                "UPDATE asset_stage_state SET status='done', updated_at=? WHERE asset_id=? AND stage_id=? AND status='needs_review'",
                (now, int(aid), stage_id),
            )
            updated += res
        return {"ok": True, "approved": updated}

    def retry_failed(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        cfg = run["config"]
        t = threading.Thread(target=self._execute_run, args=(run_id, cfg), daemon=True)
        t.start()
        return self.get_run(run_id)

    def export_to_hf(
        self,
        *,
        repo_id: str,
        asset_ids: list[int],
        private: bool = True,
        token: str | None = None,
    ) -> dict[str, Any]:
        """Stage selected assets + .txt captions + Dataset Card and upload to Hugging Face."""
        from huggingface_hub import HfApi

        export_dir = self.ws.p("exports", f"hf_{repo_id.replace('/', '_')}")
        export_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        if asset_ids:
            ph = ",".join("?" for _ in asset_ids)
            rows = self.db.query(f"SELECT id, path FROM assets WHERE id IN ({ph})", asset_ids)
            for r in rows:
                src = Path(str(r["path"]))
                if not src.is_file():
                    continue
                (export_dir / src.name).write_bytes(src.read_bytes())
                txt = src.with_suffix(".txt")
                if txt.is_file():
                    (export_dir / txt.name).write_text(txt.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                copied += 1

        readme = export_dir / "README.md"
        readme.write_text(
            f"---\ntags:\n- curator\n- vision\n---\n\n# {repo_id}\n\nExported {copied} curated assets from `curator`.\n",
            encoding="utf-8",
        )
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(folder_path=str(export_dir), repo_id=repo_id, repo_type="dataset")
        return {"ok": True, "repo_id": repo_id, "uploaded_assets": copied}
