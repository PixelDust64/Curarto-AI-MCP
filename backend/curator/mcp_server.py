"""CuratorAI Official MCP Server (Model Context Protocol).

Exposes Curator's full image dataset scraping, segmentation, deduplication,
artist alias tree, watermark QA/inpainting, local vision models, external VLM
arbitration, coverage analytics, and configurable pipelines to AI agents
(Claude Code, Cursor, Antigravity, Gemini CLI, Codex, etc.).

Usage:
  - Stdio transport (default for MCP clients):
      ./mcp.sh
      python -m curator mcp
  - Streamable HTTP / SSE transport:
      python -m curator mcp --transport http --host 127.0.0.1 --port 7871
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from fastmcp import FastMCP

from . import __version__, hardware
from .analytics import compute_coverage
from .collect.classifier import classify_many, extract_raw_urls
from .concurrency import PRIORITY_INTERACTIVE
from .dedup import find_duplicates_3level


class _ControlPlaneProxy:
    """Thin HTTP client delegating MCP calls to the live local Curator Control Plane when available."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root.resolve()
        self.base_url = (os.environ.get("CURATOR_API_URL") or "").strip().rstrip("/")
        if not self.base_url:
            port = os.environ.get("CURATOR_PORT", "7870")
            self.base_url = f"http://127.0.0.1:{port}"
        self._checked_at = 0.0
        self._available = False

    def is_available(self) -> bool:
        if os.environ.get("CURATOR_MCP_STANDALONE") == "1":
            return False
        now = time.monotonic()
        if (now - self._checked_at) < 5.0:
            return self._available
        self._checked_at = now
        try:
            with httpx.Client(timeout=0.75) as client:
                r = client.get(f"{self.base_url}/api/concurrency/status")
            if r.status_code == 200:
                data = r.json()
                ws = Path(str(data.get("workspace") or "")).resolve()
                self._available = ws == self.workspace_root
                return self._available
        except Exception:
            pass
        self._available = False
        return False

    def request(self, method: str, path: str, *, json_body: dict[str, Any] | None = None, params: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any] | None:
        if not self.is_available():
            return None
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.request(
                    method,
                    f"{self.base_url}{path}",
                    json=json_body,
                    params=params,
                    headers={"X-Curator-Source": "mcp"},
                )
            if resp.status_code < 400:
                return resp.json()
        except Exception:
            self._available = False
        return None


def build_mcp_server(workspace_path: Path | None = None) -> FastMCP:
    from .app import Container

    ctx = Container(workspace_path)
    proxy = _ControlPlaneProxy(ctx.ws.root)
    mcp = FastMCP(
        name="CuratorAI",
        instructions=(
            "CuratorAI is a local-first visual dataset scraping, segmentation, deduplication, "
            "watermark removal, vision tagging, and multimodal curation platform. "
            "SAFETY RULE: Never attempt to solve or bypass CAPTCHAs or anti-bot gates; "
            "if a collection job enters 'needs_action' or 'paused', escalate to the human user."
        ),
    )

    # ---- MCP Resources -----------------------------------------------------
    @mcp.resource("curator://manifest")
    def resource_manifest() -> str:
        return json.dumps(
            {
                "name": "CuratorAI",
                "version": __version__,
                "workspace": str(ctx.ws.root),
                "library": str(ctx.ws.library),
                "safety_rules": {"never_bypass_captcha": True, "max_workers_per_platform": 1},
                "callable_models": [m["id"] for m in ctx.model_runner.list_models()],
            },
            indent=2,
            ensure_ascii=False,
        )

    @mcp.resource("curator://analytics/coverage")
    def resource_coverage() -> str:
        return json.dumps(compute_coverage(ctx.db, ctx.aliases), indent=2, ensure_ascii=False)

    @mcp.resource("curator://models/catalog")
    def resource_models_catalog() -> str:
        return json.dumps(
            {
                "callable_models": ctx.model_runner.list_models(),
                "catalog": ctx.models.get_catalog(),
                "providers": ctx.providers.list_providers(),
            },
            indent=2,
            ensure_ascii=False,
        )

    @mcp.resource("curator://review/queue")
    def resource_review_queue() -> str:
        return json.dumps(ctx.lineage.list_review_queue(status="pending", limit=100), indent=2, ensure_ascii=False)

    # ---- System & Analytics Tools ------------------------------------------
    @mcp.tool()
    def curator_system_status() -> dict[str, Any]:
        """Get CuratorAI system health, dataset asset counts, GPU/VRAM hardware status, and model readiness."""
        counts = ctx.db.one(
            """
            SELECT
              (SELECT COUNT(*) FROM assets WHERE status='active') AS active_assets,
              (SELECT COUNT(*) FROM assets WHERE status='quarantined') AS quarantined_assets,
              (SELECT COUNT(*) FROM jobs) AS total_jobs,
              (SELECT COUNT(*) FROM alerts WHERE resolved=0) AS open_alerts
            """
        ) or {}
        models = ctx.model_runner.list_models()
        return {
            "ok": True,
            "version": __version__,
            "workspace": str(ctx.ws.root),
            "library": str(ctx.ws.library),
            "counts": counts,
            "models_ready": f"{sum(1 for m in models if m['ready'])}/{len(models)}",
            "hardware": hardware.detect(ctx.cached_bench()),
        }

    @mcp.tool()
    def curator_coverage_analytics() -> dict[str, Any]:
        """Get dataset curation coverage (% watermark cleaned, % slop, % tagged, needs_review) per artist and subset."""
        return compute_coverage(ctx.db, ctx.aliases)

    # ---- Scraping & Job Orchestration Tools --------------------------------
    @mcp.tool()
    def curator_classify_urls(raw_text_or_urls: str) -> dict[str, Any]:
        """Extract, normalize, and classify URLs (X, Instagram, Reddit, Pixiv, Boorus, Telegram, Pawchive, Hugging Face Datasets)."""
        urls = extract_raw_urls(raw_text_or_urls)
        return classify_many(urls)

    @mcp.tool()
    def curator_create_collect_job(
        urls: list[str],
        name: str = "MCP Agent Collect",
        max_items: int = 50,
        wait: bool = False,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        """Create a polite anti-blocking scraping/collection job. Stops immediately if CAPTCHA or auth wall is hit."""
        ctx.jobs.start()
        job = ctx.jobs.create_collect_job(name=name, urls=urls, options={"max_items": int(max_items)})
        if not wait:
            return {"queued": True, "job": job}
        deadline = time.time() + max(5, int(timeout_seconds))
        while time.time() < deadline:
            cur = ctx.jobs.get_job(job["id"])
            if cur["status"] in ("completed", "failed", "cancelled", "needs_action", "paused"):
                return cur
            time.sleep(0.5)
        return {"timeout": True, "job": ctx.jobs.get_job(job["id"])}

    @mcp.tool()
    def curator_job_control(job_id: str, action: str = "get") -> dict[str, Any]:
        """Inspect or control a collection job. `action` can be: 'get', 'pause', 'resume', or 'cancel'."""
        if action == "get":
            return ctx.jobs.get_job(job_id)
        if action == "pause":
            return ctx.jobs.pause_job(job_id)
        if action == "resume":
            ctx.jobs.start()
            return ctx.jobs.resume_job(job_id)
        if action == "cancel":
            return ctx.jobs.cancel_job(job_id)
        raise ValueError(f"Invalid action '{action}'. Expected get|pause|resume|cancel.")

    # ---- Library, Provenance, Aliases & Subsets ----------------------------
    @mcp.tool()
    def curator_search_assets(
        platform: str = "",
        author: str = "",
        query: str = "",
        subset_name: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Search active Library assets with automatic virtual artist alias expansion."""
        wheres = ["a.status = 'active'"]
        params: list[Any] = []
        if platform:
            wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
            params.append(platform)
        if author:
            group = ctx.aliases.resolve_author_group(author)
            ph = ",".join("?" for _ in group)
            wheres.append(f"EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND (ao.author IN ({ph}) OR ao.author LIKE ?))")
            params.extend([*group, f"%{author}%"])
        if subset_name:
            wheres.append("a.subset_name = ?")
            params.append(subset_name)
        if query:
            wheres.append(
                "EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id "
                "AND (ao.tags LIKE ? OR ao.text LIKE ? OR ao.author LIKE ?))"
            )
            params.extend([f"%{query}%", f"%{query}%", f"%{query}%"])

        where_sql = " AND ".join(wheres)
        total = (ctx.db.one(f"SELECT COUNT(*) AS n FROM assets a WHERE {where_sql}", params) or {}).get("n", 0)
        rows = ctx.db.query(
            f"""
            SELECT a.id, a.sha256, a.path, a.media_type, a.width, a.height, a.size_bytes, a.subset_name,
              (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
              (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author
            FROM assets a
            WHERE {where_sql}
            ORDER BY a.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, max(1, min(200, int(limit))), max(0, int(offset))],
        )
        return {"total": total, "items": rows}

    @mcp.tool()
    def curator_inspect_asset(asset_id: int) -> dict[str, Any]:
        """Inspect full asset record, origins, .txt caption tags on disk, 2-axis classification, and pipeline stage states."""
        asset = ctx.db.one("SELECT * FROM assets WHERE id=?", (int(asset_id),))
        if not asset:
            raise ValueError(f"Asset {asset_id} not found.")
        origins = ctx.db.query("SELECT * FROM asset_origins WHERE asset_id=?", (int(asset_id),))
        cls_row = ctx.db.one("SELECT * FROM asset_classifications WHERE asset_id=?", (int(asset_id),))
        stages = ctx.db.query("SELECT * FROM asset_stage_state WHERE asset_id=?", (int(asset_id),))
        txt_path = Path(str(asset["path"])).with_suffix(".txt")
        txt_caption = txt_path.read_text(encoding="utf-8", errors="replace").strip() if txt_path.is_file() else None
        return {
            "asset": asset,
            "txt_caption": txt_caption,
            "classification": cls_row,
            "stages": stages,
            "origins": origins,
        }

    @mcp.tool()
    def curator_manage_aliases(
        action: str = "list",
        canonical_name: str = "",
        raw_author: str = "",
        platform: str = "*",
    ) -> dict[str, Any]:
        """Manage virtual artist alias trees (`action`: 'list', 'suggestions', or 'add')."""
        if action == "list":
            return {"entities": ctx.aliases.list_entities()}
        if action == "suggestions":
            return {"suggestions": ctx.aliases.suggest_aliases()}
        if action == "add":
            ent = ctx.aliases.upsert_entity(
                canonical_name=canonical_name,
                aliases=[{"platform": platform, "raw_author": raw_author}],
            )
            return {"entity": ent}
        raise ValueError("Invalid action. Use 'list', 'suggestions', or 'add'.")

    @mcp.tool()
    def curator_split_subsets(
        name_prefix: str,
        n_splits: int = 8,
        seed: int = 42,
        author: str = "",
        platform: str = "",
        move_to_subfolders: bool = True,
    ) -> dict[str, Any]:
        """Randomly partition an artist or platform dataset into N balanced subsets while preserving single-artist provenance."""
        return ctx.ingestor.random_split_into_subsets(
            name_prefix=name_prefix,
            n_splits=n_splits,
            seed=seed,
            author=author or None,
            platform=platform or None,
            move_to_subfolders=move_to_subfolders,
        )

    @mcp.tool()
    def curator_dedup_3level(
        author: str = "",
        subset_name: str = "",
        limit: int = 100,
        phash_max_dist: int = 6,
        ssim_confirm_threshold: float = 0.85,
    ) -> dict[str, Any]:
        """Run 3-level deduplication (pHash -> FAISS -> SSIM) separating confirmed duplicates from visually similar distinct works."""
        wheres = ["a.status = 'active'", "a.media_type = 'image'"]
        params: list[Any] = []
        if author:
            group = ctx.aliases.resolve_author_group(author)
            ph = ",".join("?" for _ in group)
            wheres.append(f"EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author IN ({ph}))")
            params.extend(group)
        if subset_name:
            wheres.append("a.subset_name = ?")
            params.append(subset_name)
        rows = ctx.db.query(
            f"SELECT a.id, a.path FROM assets a WHERE {' AND '.join(wheres)} ORDER BY a.id ASC LIMIT ?",
            [*params, max(2, min(500, int(limit)))],
        )
        return find_duplicates_3level(rows, phash_max_dist=phash_max_dist, ssim_confirm_threshold=ssim_confirm_threshold)

    # ---- Vision Models, Watermark QA, VLM & Pipeline Tools -----------------
    @mcp.tool()
    def curator_list_vision_models() -> dict[str, Any]:
        """List all 15 callable local vision models and configured external VLM providers with readiness status."""
        return {
            "models": ctx.model_runner.list_models(),
            "vlm_providers": ctx.providers.list_providers()["providers"],
        }

    @mcp.tool()
    def curator_run_vision_model(
        model_id: str,
        asset_id: int | None = None,
        path: str = "",
        device: str = "auto",
        limit: int = 0,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run any local vision model (`domain-classifier`, `aesthetic-quality`, `redrocket-hydra-3.5`, `jtp-3`, `wd-v3-onnx`, `yolo-v11-bbox`, `yolo-character-face`, `yolo11x-watermark`, `lama-inpainting`, `sam-hq`, `mediapipe-landmarks`, `siglip2-embeddings`, `dinov2-embeddings`, `rapidocr`, `vlm-provider`) on an asset_id or file/folder path."""
        return ctx.model_runner.invoke(
            model_id,
            asset_id=asset_id,
            path=path or None,
            device=device,
            limit=limit,
            extra_args=extra_args,
        )

    @mcp.tool()
    def curator_vlm_analyze(
        prompt: str,
        asset_id: int | None = None,
        path: str = "",
        provider_id: str = "",
        model_override: str = "",
        max_tokens: int = 600,
    ) -> dict[str, Any]:
        """Analyze an image (by asset_id or path) using a configured VLM provider (LM Studio local or BeaverAI cloud)."""
        return ctx.model_runner.infer_vlm_provider(
            provider_id=provider_id or None,
            prompt=prompt,
            asset_id=asset_id,
            path=path or None,
            model_override=model_override or None,
            max_tokens=max_tokens,
        )

    @mcp.tool()
    def curator_watermark_preview(
        author: str = "",
        paths: list[str] | None = None,
        limit: int = 4,
        conf: float = 0.15,
        pad: int = 22,
    ) -> dict[str, Any]:
        """Detect watermarks/signatures with YOLO11x and generate non-destructive patch-based LaMa inpainted previews."""
        return ctx.watermark_qa.run_preview(
            paths=paths or None,
            author=author or None,
            limit=limit,
            conf=conf,
            pad=pad,
        )

    @mcp.tool()
    def curator_pipeline(
        action: str = "presets",
        preset: str = "cost_optimal",
        dataset_profile: str = "illustration_2d",
        author: str = "",
        subset_name: str = "",
        limit: int = 50,
        run_id: str = "",
    ) -> dict[str, Any]:
        """Manage configurable curation pipelines (`action`: 'presets', 'runs', 'start', 'status', or 'retry')."""
        if action == "presets":
            return ctx.pipeline.get_presets()
        if action == "runs":
            return {"runs": ctx.pipeline.list_runs()}
        if action == "start":
            return ctx.pipeline.start_run({
                "preset": preset,
                "dataset_profile": dataset_profile,
                "filters": {"author": author or None, "subset_name": subset_name or None, "limit": limit},
            })
        if action == "status":
            return ctx.pipeline.get_run(run_id)
        if action == "retry":
            return ctx.pipeline.retry_failed(run_id)
        raise ValueError("Invalid action. Use 'presets', 'runs', 'start', 'status', or 'retry'.")

    @mcp.tool()
    def curator_selftest(mode: str = "check", model_ids: list[str] | None = None) -> dict[str, Any]:
        """Run automated health & readiness self-test across vision models (`mode`: 'check' or 'infer')."""
        return ctx.model_runner.selftest(mode=mode, model_ids=model_ids)

    # ---- Multimodal DAG, Smart Crop, Lineage, Review Queue & Eval GT -------
    @mcp.tool()
    def curator_multimodal_classify(
        asset_id: int | None = None,
        path: str = "",
        dataset_profile: str = "illustration_2d",
        target_resolution: int | None = None,
        upscale_mode: str | None = None,
        min_crop_px: int | None = None,
        enable_hydra: bool = True,
        enable_spatial_routing: bool = True,
        enable_smart_crop: bool = True,
        enable_vlm_arbitration: bool = False,
    ) -> dict[str, Any]:
        """Classify an image across 5 independent axes (Container, Multilabel Content, Technique, Spatial Elements, Selective Relevance) with formal abstention."""
        return ctx.multimodal.classify_asset(
            asset_id=asset_id,
            path=path or None,
            dataset_profile=dataset_profile,
            target_resolution=target_resolution,
            min_crop_px=min_crop_px,
            upscale_mode=upscale_mode,
            enable_hydra=enable_hydra,
            enable_spatial_routing=enable_spatial_routing,
            enable_smart_crop=enable_smart_crop,
            enable_vlm_arbitration=enable_vlm_arbitration,
        )

    @mcp.tool()
    def curator_review_queue(
        action: str = "list",
        status: str = "pending",
        kind: str = "",
        review_id: int = 0,
        decision: str = "",
        visual_category: str = "",
        resolved_by: str = "mcp_agent",
        notes: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Inspect or resolve human/agent review queue items (`action`: 'list' or 'resolve')."""
        if action == "list":
            return ctx.lineage.list_review_queue(status=status, kind=kind, limit=limit)
        if action == "resolve":
            return ctx.lineage.resolve_review_item(
                review_id=review_id,
                decision=decision,
                visual_category=visual_category,
                resolved_by=resolved_by,
                notes=notes,
            )
        raise ValueError("Invalid action. Use 'list' or 'resolve'.")

    @mcp.tool()
    def curator_smart_crop_propose(
        asset_id: int | None = None,
        path: str = "",
        target_resolution: int = 768,
        min_crop_px: int = 0,
        upscale_mode: str = "none",
        use_sam_hq: bool = False,
    ) -> dict[str, Any]:
        """Generate a non-destructive Smart Crop candidate preserving original resolution (or optional upscale) without modifying the original file."""
        target = ctx.model_runner.resolve_target_path(asset_id=asset_id, path=path or None)
        return ctx.regions.propose_smart_crop(
            target,
            target_resolution=target_resolution,
            min_crop_px=min_crop_px,
            upscale_mode=upscale_mode,
            use_sam_hq=use_sam_hq,
        )

    @mcp.tool()
    def curator_smart_crop_decide(
        asset_id: int,
        action: str,
        crop_xyxy: list[int] | None = None,
        target_resolution: int = 768,
        upscale_mode: str = "none",
        resolved_by: str = "mcp_agent",
        notes: str = "",
    ) -> dict[str, Any]:
        """Approve (Copy-on-Write into `library/derived/smart_crop/`), keep original, or reject a Smart Crop proposal."""
        return ctx.lineage.decide_smart_crop_review(
            asset_id=asset_id,
            action=action,
            crop_xyxy=crop_xyxy,
            target_resolution=target_resolution,
            upscale_mode=upscale_mode,
            resolved_by=resolved_by,
            notes=notes,
        )

    @mcp.tool()
    def curator_retention_purge(
        asset_ids: list[int] | None = None,
        category: str = "Meme",
        reason: str = "selective_retention_purge",
        allow_delete: bool = False,
        expired_days: int | None = None,
    ) -> dict[str, Any]:
        """Selectively purge discarded memes/slop from active disk while retaining SHA-256 + pHash tombstones for future deduplication."""
        if asset_ids:
            return ctx.retention.purge_to_tombstone(
                asset_ids,
                category=category,
                reason=reason,
                allow_delete=allow_delete,
                actor="mcp_agent",
            )
        return ctx.retention.purge_expired_discarded(
            category=category,
            retention_days=expired_days,
            allow_delete=allow_delete,
            actor="mcp_agent",
        )

    @mcp.tool()
    def curator_upscale_image(
        asset_id: int | None = None,
        path: str = "",
        engine: str = "auto",
        scale: float | None = 2.0,
        resize_x: int | None = None,
        resize_y: int | None = None,
        sharpness: float = 1.0,
        color_boost: bool = False,
    ) -> dict[str, Any]:
        """Upscale an image non-destructively (`auto` prefers `fsr-vulkan-placebo` on GPU, falling back to `fsr-cas-cpu`; also supports `fsr-1.0`, `lanczos`, `bicubic`)."""
        proxied = proxy.request(
            "POST",
            "/api/upscale",
            json_body={
                "asset_id": asset_id,
                "path": path or None,
                "engine": engine,
                "scale": scale,
                "resize_x": resize_x,
                "resize_y": resize_y,
                "sharpness": sharpness,
                "color_boost": color_boost,
            },
            timeout=135.0,
        )
        if proxied is not None:
            return proxied
        target = ctx.model_runner.resolve_target_path(asset_id=asset_id, path=path or None)
        rc = "external" if engine in ("fsr-1.0", "fsr-vulkan-placebo") else "cpu"
        _, res = ctx.concurrency.run_sync(
            kind="upscale_image",
            resource_class=rc,
            fn=lambda _tc: ctx.upscaler.upscale_image(
                target,
                engine=engine,
                scale=scale,
                resize_x=resize_x,
                resize_y=resize_y,
                sharpness=sharpness,
                color_boost=color_boost,
            ),
            priority=PRIORITY_INTERACTIVE,
            source="mcp",
            payload={"engine": engine, "target": str(target)},
            timeout=130.0,
        )
        return res

    @mcp.tool()
    def curator_concurrency_status() -> dict[str, Any]:
        """Inspect unified Control Plane queues (`io`, `cpu`, `gpu`, `external`), active tasks, and GPU/VRAM leases."""
        proxied = proxy.request("GET", "/api/concurrency/status", timeout=10.0)
        if proxied is not None:
            return {**proxied, "mode": "control_plane_proxy"}
        return {**ctx.concurrency.status(), "mode": "standalone"}

    @mcp.tool()
    def curator_task_control(
        action: str = "list",
        task_id: str = "",
        status: str = "",
        resource_class: str = "",
        limit: int = 30,
    ) -> dict[str, Any]:
        """List, inspect, or cancel Control Plane tasks (`action`: 'list' | 'get' | 'cancel')."""
        if action == "list":
            proxied = proxy.request(
                "GET",
                "/api/tasks",
                params={k: v for k, v in {"status": status, "resource_class": resource_class, "limit": limit}.items() if v},
                timeout=10.0,
            )
            if proxied is not None:
                return proxied
            items = ctx.concurrency.list_tasks(
                status=status or None,
                resource_class=resource_class or None,
                limit=limit,
            )
            return {"total": len(items), "items": items}
        if action == "get":
            if not task_id:
                raise ValueError("task_id is required for action='get'")
            proxied = proxy.request("GET", f"/api/tasks/{task_id}", timeout=10.0)
            if proxied is not None:
                return proxied
            t = ctx.concurrency.get_task(task_id)
            if not t:
                raise ValueError(f"Task {task_id} not found")
            return {"task": t}
        if action == "cancel":
            if not task_id:
                raise ValueError("task_id is required for action='cancel'")
            proxied = proxy.request("POST", f"/api/tasks/{task_id}/cancel", timeout=10.0)
            if proxied is not None:
                return proxied
            t = ctx.concurrency.cancel(task_id)
            if not t:
                raise ValueError(f"Task {task_id} not found")
            return {"task": t}
        raise ValueError("Invalid action. Use 'list', 'get', or 'cancel'.")

    @mcp.tool()
    def curator_metagroup(
        mode: str = "query",
        preset_id: str = "",
        preset_ids: list[str] | None = None,
        combine_mode: str = "AND",
        rule_text: str = "",
        filters: dict[str, Any] | None = None,
        action: str = "send_to_review",
        action_params: dict[str, Any] | None = None,
        rule_name: str = "",
        description: str = "",
        dry_run: bool = False,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Discover, save, combine (AND/OR), preview (`dry_run`), and execute batch actions over metagroups (`mode`: 'presets' | 'query' | 'apply' | 'save_rule' | 'delete_rule')."""
        if mode == "presets":
            return ctx.metagroups.list_presets()
        if mode == "save_rule":
            return ctx.metagroups.save_rule(
                name=rule_name,
                description=description,
                rule_text=rule_text or None,
                filters=filters,
                default_action=action or None,
            )
        if mode == "delete_rule":
            return ctx.metagroups.delete_rule(rule_name or preset_id)
        if mode == "query":
            return ctx.metagroups.query(
                preset_id=preset_id or None,
                preset_ids=preset_ids,
                combine_mode=combine_mode,
                rule_text=rule_text or None,
                filters=filters,
                limit=limit,
            )
        if mode == "apply":
            return ctx.metagroups.apply_action(
                action=action,
                preset_id=preset_id or None,
                preset_ids=preset_ids,
                combine_mode=combine_mode,
                rule_text=rule_text or None,
                filters=filters,
                action_params=action_params,
                max_items=limit,
                dry_run=dry_run,
            )
        raise ValueError("Invalid mode. Use 'presets', 'query', 'apply', 'save_rule', or 'delete_rule'.")

    @mcp.tool()
    def curator_asset_lineage(
        asset_id: int,
        action: str = "get",
        target_sha256: str = "",
        approved_by: str = "mcp_agent",
    ) -> dict[str, Any]:
        """Inspect immutable version lineage (`asset_versions` + `multimodal_decisions`) or perform 1-click rollback (`action`: 'get' | 'rollback')."""
        if action == "get":
            return ctx.lineage.get_lineage(asset_id)
        if action == "rollback":
            return ctx.lineage.rollback_version(
                asset_id=asset_id,
                target_sha256=target_sha256,
                approved_by=approved_by,
            )
        raise ValueError("Invalid action. Use 'get' or 'rollback'.")

    @mcp.tool()
    def curator_eval_ground_truth(
        action: str = "list",
        split: str = "",
        unlabeled_only: bool = False,
        total_sample_clusters: int = 300,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Manage anti-leakage stratified evaluation splits (`action`: 'build_splits' | 'list')."""
        if action == "build_splits":
            return ctx.eval_gt.build_splits(total_sample_clusters=total_sample_clusters)
        if action == "list":
            return ctx.eval_gt.list_ground_truth(split=split, unlabeled_only=unlabeled_only, limit=limit)
        raise ValueError("Invalid action. Use 'build_splits' or 'list'.")

    return mcp
