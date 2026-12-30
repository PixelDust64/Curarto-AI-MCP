"""Servidor FastAPI do curator: API REST, SSE ao vivo, mídia/thumbnails e SPA estático."""
from __future__ import annotations

import asyncio
import importlib.util
import shutil
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, hardware
from .alerts import Alerts
from .aliases import AliasManager
from .analytics import compute_coverage
from .collect.classifier import classify_many, extract_raw_urls
from .collect.credentials import CredentialManager
from .collect.platforms import BOORU_SOURCES, PlatformRegistry
from .concurrency import (
    BackendUnavailableError,
    BackpressureError,
    ConcurrencyManager,
    PRIORITY_INTERACTIVE,
    PRIORITY_NORMAL,
    ResourceBudgetError,
    get_resource_profile,
)
from .config import ROOT, Settings
from .db import Database, jdump, jload, now_iso
from .events import EventBus
from .image_optimizer import optimize_image_file
from .ingest import Ingestor, sha256_file
from .jobs import JobManager
from .model_runner import VisionModelRunner
from .models_providers import ExternalProviderManager, ModelCatalogManager
from .pipeline import PipelineManager
from .prefly import PreFlyManager
from .prefly_trainer import PreFlyLabManager
from .updater import ToolUpdater
from .vision.classical_ml import ClassicalMLService, collect_image_files
from .vision.decision_engine import MultimodalDecisionService
from .vision.eval_clusters import EvalGroundTruthManager
from .vision.lineage_and_review import LineageAndReviewService
from .vision.metagroups import MetagroupService
from .vision.region_analyzer import RegionAnalyzer
from .vision.retention import RetentionManager
from .vision.upscaler import UpscalerService, install_fsr_cli
from .vision.vram_pool import ResidentVisionPool
from .watermark_qa import WatermarkQAManager
from .workspace import SUBDIRS, Workspace


class ClassifyBody(BaseModel):
    text: str = ""
    filename: str = ""


class CollectJobBody(BaseModel):
    name: str = ""
    urls: list[str] = Field(default_factory=list)
    raw_text: str = ""
    booru_source: str | None = None
    booru_tags: str = ""
    options: dict[str, Any] = Field(default_factory=dict)


class CredentialBody(BaseModel):
    platform: str
    name: str = ""
    cred_type: str = "cookies_file"  # cookies_file | cookies_browser | api_key
    priority: int = 100
    cookies_text: str | None = None
    browser: str | None = None
    browser_profile: str | None = None
    username: str | None = None
    user_id: str | None = None
    api_key: str | None = None


class PlatformPatchBody(BaseModel):
    paused: bool | None = None
    sleep_request: list[float] | None = None
    sleep_download: list[float] | None = None
    sleep_item: list[float] | None = None
    cooldown_429_s: list[float] | None = None
    default_max_items: int | None = None
    notes: str | None = None


class PresetBody(BaseModel):
    name: str
    kind: str = "link_list"  # link_list | booru_query
    payload: dict[str, Any] = Field(default_factory=dict)


class SubsetBody(BaseModel):
    name: str
    description: str = ""
    asset_ids: list[int] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)


class ModelCreateBody(BaseModel):
    id: str | None = None
    name: str
    category: str = "other"
    runtime: str = "pytorch"
    source: str = "local"
    local_path: str = ""
    vram_gb: float = 0.0
    enabled: bool = True
    description: str = ""


class ModelPatchBody(BaseModel):
    name: str | None = None
    category: str | None = None
    runtime: str | None = None
    source: str | None = None
    local_path: str | None = None
    vram_gb: float | None = None
    enabled: bool | None = None
    description: str | None = None


class OptionalToolsBody(BaseModel):
    wfd_path: str = ""


class ProviderCreateBody(BaseModel):
    name: str
    provider_type: str = "local_openai"
    location: str = "local"  # local | lan | cloud
    base_url: str = ""
    model_id: str = ""
    api_key: str = ""
    capabilities: list[str] = Field(default_factory=lambda: ["vision", "tagging"])
    enabled: bool = True
    notes: str = ""


class ProviderPatchBody(BaseModel):
    name: str | None = None
    provider_type: str | None = None
    location: str | None = None
    base_url: str | None = None
    model_id: str | None = None
    api_key: str | None = None
    capabilities: list[str] | None = None
    enabled: bool | None = None
    notes: str | None = None


class RandomSplitBody(BaseModel):
    name_prefix: str
    n_splits: int = 8
    seed: int = 42
    author: str | None = None
    platform: str | None = None
    asset_ids: list[int] | None = None
    move_to_subfolders: bool = True


class AliasItemBody(BaseModel):
    platform: str = "*"
    raw_author: str


class AliasUpsertBody(BaseModel):
    canonical_name: str
    aliases: list[AliasItemBody] = Field(default_factory=list)
    notes: str = ""


class WatermarkPreviewBody(BaseModel):
    paths: list[str] | None = None
    directories: list[str] | None = None
    author: str | None = None
    limit: int = 6
    conf: float = 0.15
    pad: int = 22


class WatermarkApplyBody(BaseModel):
    directories: list[str]
    conf: float = 0.15
    pad: int = 22
    output_mode: str = "derived_folder"  # derived_folder | in_place_with_backup
    sample_count: int = 6
    recursive: bool = True
    max_images: int = 0


class PipelineRunBody(BaseModel):
    preset: str = "cost_optimal"
    dataset_profile: str = "illustration_2d"
    stages: list[dict[str, Any]] | None = None
    filters: dict[str, Any] = Field(default_factory=dict)


class PipelineApproveBody(BaseModel):
    asset_ids: list[int]
    stage_id: str = "watermark"


class Dedup3LevelBody(BaseModel):
    author: str | None = None
    subset_name: str | None = None
    limit: int = 100
    phash_max_dist: int = 6
    ssim_confirm_threshold: float = 0.85


class ModelInvokeBody(BaseModel):
    asset_id: int | None = None
    path: str | None = None
    device: str = "auto"
    limit: int = 0
    recursive: bool = False
    extra_args: list[str] | None = None


class ModelSelftestBody(BaseModel):
    mode: str = "check"  # check | infer
    model_ids: list[str] | None = None
    device: str = "auto"


class ProviderInferBody(BaseModel):
    prompt: str
    asset_id: int | None = None
    path: str | None = None
    model_override: str | None = None
    max_tokens: int = 600
    temperature: float = 0.1


class EvalBuildSplitsBody(BaseModel):
    total_sample_clusters: int = 300
    phash_threshold: int = 8
    seed: int = 2026


class EvalLabelBody(BaseModel):
    cluster_id: str
    container_type: str
    content_types: list[str] = Field(default_factory=list)
    techniques: list[str] = Field(default_factory=list)
    relevance_illustration_2d: str = "relevant"
    annotator: str = "human"
    notes: str = ""


class SmartCropProposeBody(BaseModel):
    asset_id: int | None = None
    path: str | None = None
    target_resolution: int = 768
    min_crop_px: int = 0
    upscale_mode: str = "none"
    max_interior_text_ratio: float = 0.12
    use_sam_hq: bool = False
    device: str = "auto"


class SmartCropDecideBody(BaseModel):
    asset_id: int
    action: str  # approve | keep_original | reject
    crop_xyxy: list[int] | None = None
    target_resolution: int = 768
    upscale_mode: str = "none"
    resolved_by: str = "human"
    notes: str = ""


class RollbackVersionBody(BaseModel):
    target_sha256: str = ""
    approved_by: str = "human"


class MultimodalClassifyBody(BaseModel):
    asset_id: int | None = None
    path: str | None = None
    dataset_profile: str = "illustration_2d"
    target_resolution: int | None = None
    min_crop_px: int | None = None
    upscale_mode: str | None = None
    min_resolution_px: int | None = None
    min_quality_score: float | None = None
    tau_low: float | None = None
    tau_high: float | None = None
    enable_hydra: bool = True
    enable_spatial_routing: bool = True
    enable_smart_crop: bool = True
    enable_vlm_arbitration: bool = False
    use_resident_pool: bool = True
    device: str = "auto"


class RetentionPurgeBody(BaseModel):
    asset_ids: list[int] = Field(default_factory=list)
    category: str = "Meme"
    reason: str = "selective_retention_purge"
    policy_name: str = "manual"
    allow_delete: bool = False
    actor: str = "user"


class RetentionExpiredBody(BaseModel):
    category: str = "Meme"
    retention_days: int | None = None
    allow_delete: bool = False
    actor: str = "retention_scheduler"


class ReviewResolveBody(BaseModel):
    review_id: int
    decision: str  # relevant | potentially_relevant | not_relevant
    visual_category: str = ""
    resolved_by: str = "human"
    notes: str = ""


class UpscaleBody(BaseModel):
    asset_id: int | None = None
    path: str | None = None
    engine: str = "fsr-1.0"
    scale: float | None = 2.0
    resize_x: int | None = None
    resize_y: int | None = None
    sharpness: float = 1.0
    color_boost: bool = False
    output_dir: str = ""


class ClassicalTrainBody(BaseModel):
    dataset_dir: str | None = None
    samples: list[dict[str, Any]] | None = None
    paths: list[str] | None = None
    n_estimators: int = 200
    max_depth: int | None = 16
    n_neighbors: int = 5
    metric: str = "cosine"
    contamination: float = 0.05
    max_per_class: int = 500


class ClassicalPredictBody(BaseModel):
    asset_ids: list[int] | None = None
    paths: list[str] | None = None
    limit: int = Field(default=200, ge=1, le=2000)
    backend: str | None = None  # None (auto GPU-preferred) | "gpu" | "cpu"
    device: str = "cuda:0"


class ConcurrencyConfigPatchBody(BaseModel):
    cpu_workers: int | None = Field(default=None, ge=1, le=64)
    gpu_preferred: bool | None = None
    ram_reserve_mb: int | None = Field(default=None, ge=64, le=65536)


class ClassicalPhashBody(BaseModel):
    asset_ids: list[int] | None = None
    paths: list[str] | None = None
    hash_size: int = Field(default=8, ge=4, le=16)
    hamming_threshold: int = Field(default=8, ge=0, le=64)
    cluster_duplicates: bool = True
    limit: int = Field(default=500, ge=1, le=5000)


class MetagroupQueryBody(BaseModel):
    preset_id: str | None = None
    preset_ids: list[str] | None = None
    combine_mode: str = "AND"
    rule_text: str | None = None
    filters: dict[str, Any] | None = None
    limit: int = 200
    offset: int = 0


class MetagroupApplyBody(BaseModel):
    action: str  # send_to_review | create_subset | classify_multimodal | watermark_preview | upscale | retention_purge
    preset_id: str | None = None
    preset_ids: list[str] | None = None
    combine_mode: str = "AND"
    rule_text: str | None = None
    filters: dict[str, Any] | None = None
    action_params: dict[str, Any] = Field(default_factory=dict)
    max_items: int = 200
    dry_run: bool = False


class MetagroupRuleSaveBody(BaseModel):
    name: str
    description: str = ""
    rule_text: str | None = None
    filters: dict[str, Any] | None = None
    default_action: str | None = None


class SandboxUpscalePreviewBody(BaseModel):
    asset_id: int
    target: int = 768
    engine: str = "fsr-cas-cpu"  # auto | fsr-vulkan-placebo | fsr-cas-cpu | fsr-1.0 | lanczos | bicubic
    sharpness: float = 0.85
    color_boost: bool = False


class PreFlyRunBody(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["siglip384", "dinov2_large"])
    platform: str | None = None
    author: str | None = None
    batch_size: int | None = None


class PreFlyQuarantineBody(BaseModel):
    asset_ids: list[int] = Field(default_factory=list)
    category_overrides: dict[str, str] = Field(default_factory=dict)


class PreFlyVlmAnalyzeBody(BaseModel):
    provider_id: str
    model_override: str | None = None
    overwrite: bool = False
    max_images: int = 0
    secondary_threshold: float = 0.55
    concurrency: int = 2


class PreFlyTrainBody(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["siglip384", "dinov2_large"])
    mode: str = "multiclass"  # multiclass | multilabel
    epochs: int = 200
    lr: float = 1.5e-3
    dropout: float = 0.35
    use_vlm_multilabel: bool = True
    batch_size: int | None = None


class AssetsDeleteBody(BaseModel):
    asset_ids: list[int] = Field(default_factory=list)
    below_px: int | None = None
    platform: str | None = None
    author: str | None = None
    q: str | None = None
    permanent: bool = False


class AssetsOptimizeBody(BaseModel):
    asset_ids: list[int] = Field(default_factory=list)
    platform: str | None = None
    author: str | None = None
    q: str | None = None
    res_mode: str = "all"
    res_threshold: int = 256
    only_above_px: int = 0
    only_above_mb: float = 0.0
    max_dimension_px: int = 0
    format: str = "keep"  # keep | auto | webp | jpg | png
    quality: int = 88
    alpha_mode: str = "preserve"  # preserve | flatten_white | flatten_black
    flatten_layers: bool = True


class Container:
    def __init__(self, workspace_path: Path | None = None):
        self.settings = Settings(workspace_path)
        self.ws = Workspace(self.settings)
        self.ws.ensure()
        self.db = Database(self.settings.db_path)
        self.bus = EventBus()
        self.concurrency = ConcurrencyManager(self.ws, self.db, self.bus, settings=self.settings)
        self.alerts = Alerts(self.db, self.bus)
        self.platforms = PlatformRegistry(self.ws.p("config"))
        self.credentials = CredentialManager(self.ws, self.db, self.platforms)
        self.ingestor = Ingestor(self.ws, self.db, self.bus, self.settings)
        self.retention = RetentionManager(self.db, self.settings)
        self.aliases = AliasManager(self.db)
        self.updater = ToolUpdater(self.settings, self.db, self.bus, self.alerts)
        self.models = ModelCatalogManager(self.ws)
        self.providers = ExternalProviderManager(self.ws)
        self.model_runner = VisionModelRunner(self.ws, self.db, self.providers, concurrency=self.concurrency)
        self.vram_pool = ResidentVisionPool(self.ws, concurrency=self.concurrency)
        self.regions = RegionAnalyzer(self.ws, self.model_runner)
        self.eval_gt = EvalGroundTruthManager(self.ws, self.db, self.aliases)
        self.multimodal = MultimodalDecisionService(
            ws=self.ws,
            db=self.db,
            runner=self.model_runner,
            settings=self.settings,
            region_analyzer=self.regions,
            vram_pool=self.vram_pool,
        )
        self.lineage = LineageAndReviewService(self.ws, self.db)
        self.upscaler = UpscalerService(self.ws)
        self.classical_ml = ClassicalMLService(self.ws, concurrency=self.concurrency)
        self.prefly = PreFlyManager(self.ws, self.db, self.bus, self.settings, concurrency=self.concurrency)
        self.prefly_lab = PreFlyLabManager(self.ws, self.bus, self.providers, self.settings)
        self.watermark_qa = WatermarkQAManager(self.ws, self.db)
        self.metagroups = MetagroupService(
            db=self.db,
            aliases=self.aliases,
            ingestor=self.ingestor,
            multimodal=self.multimodal,
            watermark_qa=self.watermark_qa,
            upscaler=self.upscaler,
            retention=self.retention,
        )
        self.pipeline = PipelineManager(
            ws=self.ws,
            db=self.db,
            bus=self.bus,
            aliases=self.aliases,
            prefly=self.prefly,
            watermark_qa=self.watermark_qa,
        )
        self.library_undo_stack: list[list[dict[str, Any]]] = []
        self.jobs = JobManager(
            ws=self.ws,
            settings=self.settings,
            db=self.db,
            bus=self.bus,
            alerts=self.alerts,
            platforms=self.platforms,
            credentials=self.credentials,
            ingestor=self.ingestor,
        )
        self.bench_file = self.ws.p("state", "benchmark.json")

    def cached_bench(self) -> dict[str, Any] | None:
        if self.bench_file.exists():
            return jload(self.bench_file.read_text(encoding="utf-8"), None)
        return None


def create_app(workspace_path: Path | None = None) -> FastAPI:
    ctx = Container(workspace_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ctx.concurrency.start()
        ctx.jobs.start()
        ctx.updater.start_background_check()
        yield
        ctx.jobs.stop()
        ctx.concurrency.stop()

    app = FastAPI(
        title="curator API",
        version=__version__,
        description=(
            "Headless-ready REST & SSE API for dataset scraping, URL segmentation, "
            "anti-blocking job orchestration, asset ingestion, and subset curation."
        ),
        lifespan=lifespan,
    )
    app.state.ctx = ctx

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- Sistema, Workspace e Hardware -------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        counts = ctx.db.one(
            """
            SELECT
              (SELECT COUNT(*) FROM assets WHERE status='active') AS assets,
              (SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')) AS active_jobs,
              (SELECT COUNT(*) FROM alerts WHERE resolved=0) AS open_alerts
            """
        ) or {}
        return {
            "ok": True,
            "version": __version__,
            "workspace": str(ctx.ws.root),
            "library": str(ctx.ws.library),
            "db": str(ctx.settings.db_path),
            **counts,
        }

    @app.get("/api/agent/manifest", tags=["agent"])
    def agent_manifest() -> dict[str, Any]:
        """Machine-readable contract for autonomous agents, MCP bridges, and automated test harnesses."""
        return {
            "name": "curator",
            "version": __version__,
            "headless": True,
            "openapi_url": "/openapi.json",
            "swagger_docs_url": "/docs",
            "redoc_url": "/redoc",
            "sse_stream_url": "/api/events",
            "job_state_machine": {
                "active_states": ["queued", "running"],
                "terminal_states": ["completed", "failed", "cancelled"],
                "human_gate_states": ["needs_action", "paused"],
            },
            "safety_rules": {
                "never_bypass_captcha": True,
                "on_needs_action": (
                    "Stop automated retries immediately and escalate to the human operator "
                    "(e.g. CAPTCHA/checkpoint or expired session credentials)."
                ),
                "max_concurrent_workers_per_platform": 1,
            },
            "capabilities": [
                {"id": "system.health", "method": "GET", "path": "/api/health"},
                {"id": "system.dashboard", "method": "GET", "path": "/api/dashboard"},
                {"id": "system.environment", "method": "GET", "path": "/api/environment"},
                {"id": "system.hardware", "method": "GET", "path": "/api/hardware"},
                {"id": "system.benchmark", "method": "POST", "path": "/api/hardware/benchmark"},
                {"id": "tools.status", "method": "GET", "path": "/api/tools"},
                {"id": "tools.update", "method": "POST", "path": "/api/tools/update"},
                {"id": "collect.classify", "method": "POST", "path": "/api/classify"},
                {"id": "collect.extractors", "method": "GET", "path": "/api/extractors"},
                {"id": "collect.booru_sources", "method": "GET", "path": "/api/booru/sources"},
                {"id": "platforms.list", "method": "GET", "path": "/api/platforms"},
                {"id": "platforms.patch", "method": "PATCH", "path": "/api/platforms/{platform}"},
                {"id": "jobs.list", "method": "GET", "path": "/api/jobs"},
                {"id": "jobs.create_collect", "method": "POST", "path": "/api/jobs/collect"},
                {"id": "jobs.get", "method": "GET", "path": "/api/jobs/{job_id}"},
                {"id": "jobs.capture", "method": "GET", "path": "/api/jobs/{job_id}/items/{item_id}/capture"},
                {"id": "jobs.pause", "method": "POST", "path": "/api/jobs/{job_id}/pause"},
                {"id": "jobs.resume", "method": "POST", "path": "/api/jobs/{job_id}/resume"},
                {"id": "jobs.cancel", "method": "POST", "path": "/api/jobs/{job_id}/cancel"},
                {"id": "assets.list", "method": "GET", "path": "/api/assets"},
                {"id": "assets.get", "method": "GET", "path": "/api/assets/{asset_id}"},
                {"id": "subsets.list", "method": "GET", "path": "/api/subsets"},
                {"id": "subsets.create", "method": "POST", "path": "/api/subsets"},
                {"id": "subsets.random_split", "method": "POST", "path": "/api/subsets/random-split"},
                {"id": "aliases.list", "method": "GET", "path": "/api/aliases"},
                {"id": "aliases.upsert", "method": "POST", "path": "/api/aliases"},
                {"id": "aliases.suggestions", "method": "GET", "path": "/api/aliases/suggestions"},
                {"id": "models.catalog", "method": "GET", "path": "/api/models/catalog"},
                {"id": "models.callable", "method": "GET", "path": "/api/models/callable"},
                {"id": "models.invoke", "method": "POST", "path": "/api/models/{model_id}/invoke"},
                {"id": "models.selftest", "method": "POST", "path": "/api/models/selftest"},
                {"id": "providers.list", "method": "GET", "path": "/api/providers"},
                {"id": "providers.test", "method": "POST", "path": "/api/providers/{provider_id}/test"},
                {"id": "providers.infer", "method": "POST", "path": "/api/providers/{provider_id}/infer"},
                {"id": "prefly.status", "method": "GET", "path": "/api/prefly/status"},
                {"id": "prefly.run", "method": "POST", "path": "/api/prefly/run"},
                {"id": "watermark.directories", "method": "GET", "path": "/api/watermark/directories"},
                {"id": "watermark.preview", "method": "POST", "path": "/api/watermark/preview"},
                {"id": "watermark.apply", "method": "POST", "path": "/api/watermark/apply"},
                {"id": "watermark.apply_status", "method": "GET", "path": "/api/watermark/apply/status"},
                {"id": "watermark.list", "method": "GET", "path": "/api/watermark/list"},
                {"id": "dedup.3level", "method": "POST", "path": "/api/dedup/3level"},
                {"id": "retention.purge", "method": "POST", "path": "/api/retention/purge"},
                {"id": "retention.purge_expired", "method": "POST", "path": "/api/retention/purge-expired"},
                {"id": "analytics.coverage", "method": "GET", "path": "/api/analytics/coverage"},
                {"id": "pipeline.presets", "method": "GET", "path": "/api/pipeline/presets"},
                {"id": "pipeline.runs", "method": "GET", "path": "/api/pipeline/runs"},
                {"id": "pipeline.run", "method": "POST", "path": "/api/pipeline/run"},
                {"id": "pipeline.retry", "method": "POST", "path": "/api/pipeline/runs/{run_id}/retry"},
                {"id": "settings.get", "method": "GET", "path": "/api/settings"},
                {"id": "settings.patch", "method": "PATCH", "path": "/api/settings"},
                {"id": "vision.classify", "method": "POST", "path": "/api/vision/classify"},
                {"id": "vision.pool_status", "method": "GET", "path": "/api/vision/pool/status"},
                {"id": "eval.build_splits", "method": "POST", "path": "/api/eval/splits/build"},
                {"id": "eval.ground_truth", "method": "GET", "path": "/api/eval/ground-truth"},
                {"id": "eval.label", "method": "POST", "path": "/api/eval/ground-truth/label"},
                {"id": "smart_crop.propose", "method": "POST", "path": "/api/smart-crop/propose"},
                {"id": "smart_crop.decide", "method": "POST", "path": "/api/smart-crop/decide"},
                {"id": "assets.versions", "method": "GET", "path": "/api/assets/{asset_id}/versions"},
                {"id": "assets.rollback", "method": "POST", "path": "/api/assets/{asset_id}/rollback"},
                {"id": "review_queue.list", "method": "GET", "path": "/api/review-queue"},
                {"id": "review_queue.resolve", "method": "POST", "path": "/api/review-queue/resolve"},
                {"id": "upscale.engines", "method": "GET", "path": "/api/upscale/engines"},
                {"id": "upscale.run", "method": "POST", "path": "/api/upscale"},
                {"id": "metagroups.presets", "method": "GET", "path": "/api/metagroups/presets"},
                {"id": "metagroups.save_rule", "method": "POST", "path": "/api/metagroups/rules"},
                {"id": "metagroups.delete_rule", "method": "DELETE", "path": "/api/metagroups/rules/{rule_id}"},
                {"id": "metagroups.query", "method": "POST", "path": "/api/metagroups/query"},
                {"id": "metagroups.apply", "method": "POST", "path": "/api/metagroups/apply"},
                {"id": "alerts.list", "method": "GET", "path": "/api/alerts"},
                {"id": "alerts.resolve", "method": "POST", "path": "/api/alerts/{alert_id}/resolve"},
            ],
            "mcp_server": {
                "name": "CuratorAI",
                "stdio_command": "./mcp.sh",
                "python_module": "python -m curator mcp",
                "http_command": "python -m curator mcp --transport http --port 7871",
            },
        }

    @app.get("/api/dashboard")
    def dashboard_overview() -> dict[str, Any]:
        counts = ctx.db.one(
            """
            SELECT
              (SELECT COUNT(*) FROM assets WHERE status='active') AS total_assets,
              (SELECT COALESCE(SUM(size_bytes), 0) FROM assets WHERE status='active') AS dataset_bytes,
              (SELECT COUNT(*) FROM jobs) AS total_jobs,
              (SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')) AS active_jobs,
              (SELECT COUNT(*) FROM jobs WHERE status='completed') AS completed_jobs,
              (SELECT COUNT(*) FROM credentials WHERE enabled=1) AS enabled_credentials
            """
        ) or {}
        try:
            ctx.ws.library.mkdir(parents=True, exist_ok=True)
            du = shutil.disk_usage(ctx.ws.library)
            disk = {"total": du.total, "used": du.used, "free": du.free}
        except OSError:
            disk = {"total": 0, "used": 0, "free": 0}

        recent_jobs = ctx.jobs.list_jobs(limit=5)
        recent_assets = ctx.db.query(
            """
            SELECT a.id, a.media_type, a.ext, a.width, a.height, a.created_at,
              (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
              (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author
            FROM assets a
            WHERE a.status='active'
            ORDER BY a.id DESC
            LIMIT 6
            """
        )
        gpus, _ = hardware.nvidia_smi()
        runtime_mods = {
            "pytorch": importlib.util.find_spec("torch") is not None,
            "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
            "hydra_pyvips": importlib.util.find_spec("pyvips") is not None,
            "yolo_sam": (
                importlib.util.find_spec("ultralytics") is not None
                and importlib.util.find_spec("segment_anything") is not None
            ),
            "siglip_faiss": (
                importlib.util.find_spec("open_clip") is not None
                and importlib.util.find_spec("faiss") is not None
            ),
            "ocr": importlib.util.find_spec("rapidocr") is not None,
        }
        return {
            "counts": counts,
            "disk": disk,
            "workspace_root": str(ctx.ws.root),
            "library_path": str(ctx.ws.library),
            "db_path": str(ctx.settings.db_path),
            "tools": ctx.updater.status(),
            "runtime_stacks": runtime_mods,
            "gpus": gpus,
            "subsets_count": len(ctx.ingestor.list_subsets()),
            "recent_jobs": recent_jobs,
            "recent_assets": recent_assets,
        }

    @app.get("/api/environment")
    def environment_status() -> dict[str, Any]:
        script = ROOT / "scripts" / "bootstrap.py"
        proc = subprocess.run([sys.executable, str(script), "status"], capture_output=True, text=True, timeout=30)
        if proc.returncode == 0 and proc.stdout.strip():
            return jload(proc.stdout, {"ready": False})
        return {"ready": False, "error": (proc.stderr or proc.stdout)[:400]}

    @app.get("/api/workspace")
    def workspace_info() -> dict[str, Any]:
        state = jload(
            ctx.ws.p("state", "summary.json").read_text(encoding="utf-8")
            if ctx.ws.p("state", "summary.json").exists() else "",
            {"total_assets": 0, "total_bytes": 0, "by_platform": []},
        )
        folders = [
            {"rel": sub, "path": str(ctx.ws.p(sub)), "description": desc}
            for sub, desc in SUBDIRS.items()
        ]
        return {
            "root": str(ctx.ws.root),
            "library": str(ctx.ws.library),
            "db": str(ctx.settings.db_path),
            "folders": folders,
            "state": state,
            "subsets": ctx.ingestor.list_subsets(),
        }

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return ctx.settings.data

    @app.patch("/api/settings")
    def patch_settings(patch: dict[str, Any]) -> dict[str, Any]:
        ctx.settings.update(patch)
        return ctx.settings.data

    @app.get("/api/hardware")
    def get_hardware() -> dict[str, Any]:
        hw_cfg = ctx.settings.get("hardware", {}) or {}
        return hardware.detect(
            ctx.cached_bench(),
            disabled_gpus=hw_cfg.get("disabled_gpus") or [],
            allow_cpu=bool(hw_cfg.get("allow_cpu_inference", False)),
        )

    @app.post("/api/hardware/benchmark")
    def run_benchmark(device: str = Query(default="auto")) -> dict[str, Any]:
        hw_cfg = ctx.settings.get("hardware", {}) or {}
        b = hardware.benchmark(device=device)
        existing = ctx.cached_bench() or {}
        if "device" in existing:
            store: dict[str, Any] = {str(existing["device"]): existing}
        elif isinstance(existing, dict):
            store = dict(existing)
        else:
            store = {}
        dev_key = str(b.get("device") or device)
        store[dev_key] = b
        ctx.bench_file.parent.mkdir(parents=True, exist_ok=True)
        ctx.bench_file.write_text(jdump(store), encoding="utf-8")
        return hardware.detect(
            store,
            disabled_gpus=hw_cfg.get("disabled_gpus") or [],
            allow_cpu=bool(hw_cfg.get("allow_cpu_inference", False)),
        )

    # ---- Scrapers (auto-update) --------------------------------------------
    @app.get("/api/tools")
    def get_tools() -> dict[str, Any]:
        return ctx.updater.status()

    @app.post("/api/tools/update")
    def update_tools(
        channel: str | None = Query(default=None),
        package: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return ctx.updater.update_now(channel=channel, reason="manual", package=package)

    # ---- Eventos ao vivo (SSE) ---------------------------------------------
    @app.get("/api/events")
    async def sse_events():
        q = ctx.bus.subscribe()

        async def gen():
            try:
                yield "data: {\"event\":\"connected\",\"data\":{}}\n\n"
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=20.0)
                        yield f"data: {msg}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                ctx.bus.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---- Classificação e Segmentação de Links ------------------------------
    @app.post("/api/classify")
    def classify_links(body: ClassifyBody) -> dict[str, Any]:
        urls = extract_raw_urls(body.text, body.filename)
        return classify_many(urls)

    @app.post("/api/classify/upload")
    async def classify_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        raw_bytes = await file.read()
        text = raw_bytes.decode("utf-8", errors="replace")
        urls = extract_raw_urls(text, file.filename or "")
        return {"filename": file.filename, **classify_many(urls)}

    @app.get("/api/booru/sources")
    def list_booru_sources() -> dict[str, Any]:
        return {"sources": BOORU_SOURCES}

    @app.get("/api/extractors")
    def list_extractors(q: str = "") -> dict[str, Any]:
        """Retorna todas as categorias/subcategorias e exemplos reais suportados pelo gallery-dl instalado."""
        grouped: dict[str, dict[str, Any]] = {}
        try:
            from gallery_dl import extractor as gdl_ext  # type: ignore

            for ex in gdl_ext.extractors():
                cat = getattr(ex, "category", None)
                if not cat or cat in ("noop", "oauth", "generic", "recursive", "directlink"):
                    continue
                entry = grouped.setdefault(cat, {"category": cat, "subcategories": [], "examples": []})
                sub = getattr(ex, "subcategory", "")
                if sub and sub not in entry["subcategories"]:
                    entry["subcategories"].append(sub)
                example = getattr(ex, "example", "")
                if example and example not in entry["examples"] and len(entry["examples"]) < 5:
                    entry["examples"].append(example)
        except Exception as exc:
            return {"total_categories": 0, "items": [], "error": str(exc)}

        needle = q.strip().lower()
        items = sorted(grouped.values(), key=lambda x: x["category"])
        if needle:
            items = [
                it for it in items
                if needle in it["category"].lower()
                or any(needle in s.lower() for s in it["subcategories"])
                or any(needle in ex.lower() for ex in it["examples"])
            ]
        return {"total_categories": len(grouped), "matched": len(items), "items": items}

    # ---- Plataformas & Anti-bloqueio ---------------------------------------
    @app.get("/api/platforms")
    def list_platforms() -> dict[str, Any]:
        return {"platforms": ctx.jobs.platform_states()}

    @app.patch("/api/platforms/{platform}")
    def patch_platform(platform: str, body: PlatformPatchBody) -> dict[str, Any]:
        patch = {k: v for k, v in body.model_dump().items() if v is not None and k != "paused"}
        if patch:
            ctx.platforms.update_platform(platform, patch)
        if body.paused is not None:
            ctx.jobs.set_platform_paused(platform, body.paused, reason="Changed manually" if body.paused else None)
        return {"platforms": ctx.jobs.platform_states()}

    # ---- Cookies e Credenciais ---------------------------------------------
    @app.get("/api/credentials")
    def list_credentials(platform: str | None = None) -> dict[str, Any]:
        return {"credentials": ctx.credentials.list(platform)}

    @app.post("/api/credentials")
    def create_credential(body: CredentialBody) -> dict[str, Any]:
        row = ctx.credentials.add(
            platform=body.platform,
            name=body.name,
            cred_type=body.cred_type,
            priority=body.priority,
            cookies_text=body.cookies_text,
            browser=body.browser,
            browser_profile=body.browser_profile,
            username=body.username,
            user_id=body.user_id,
            api_key=body.api_key,
        )
        return {"credential": row}

    @app.post("/api/credentials/{cred_id}/validate")
    def validate_credential(cred_id: int) -> dict[str, Any]:
        try:
            return {"credential": ctx.credentials.validate(cred_id)}
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.patch("/api/credentials/{cred_id}")
    def toggle_credential(cred_id: int, enabled: bool = Query(...)) -> dict[str, Any]:
        try:
            return {"credential": ctx.credentials.toggle(cred_id, enabled)}
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/api/credentials/{cred_id}")
    def delete_credential(cred_id: int) -> dict[str, Any]:
        ctx.credentials.delete(cred_id)
        return {"ok": True}

    # ---- Presets (listas de links e queries de booru) ----------------------
    @app.get("/api/presets")
    def list_presets() -> dict[str, Any]:
        rows = ctx.db.query("SELECT * FROM presets ORDER BY id DESC")
        for r in rows:
            r["payload"] = jload(r.pop("payload_json", "{}"), {})
        return {"presets": rows}

    @app.post("/api/presets")
    def create_preset(body: PresetBody) -> dict[str, Any]:
        pid = ctx.db.execute(
            "INSERT INTO presets(name, kind, payload_json, created_at) VALUES (?,?,?,?)",
            (body.name.strip() or "Preset", body.kind, jdump(body.payload), now_iso()),
        )
        return {"id": pid, "ok": True}

    @app.delete("/api/presets/{preset_id}")
    def delete_preset(preset_id: int) -> dict[str, Any]:
        ctx.db.execute("DELETE FROM presets WHERE id=?", (preset_id,))
        return {"ok": True}

    # ---- Jobs de Coleta ----------------------------------------------------
    @app.get("/api/jobs")
    def list_jobs(limit: int = 100) -> dict[str, Any]:
        return {"jobs": ctx.jobs.list_jobs(limit=limit)}

    @app.post("/api/jobs/collect")
    def create_collect_job(body: CollectJobBody) -> dict[str, Any]:
        urls = list(body.urls)
        if body.raw_text:
            urls.extend(extract_raw_urls(body.raw_text))
        if body.booru_source:
            q = body.booru_tags.strip().replace(" ", "+")
            urls.append(f"booru://{body.booru_source}/{q}")
        try:
            job = ctx.jobs.create_collect_job(name=body.name, urls=urls, options=body.options)
            return {"job": job}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        try:
            return {"job": ctx.jobs.get_job(job_id)}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/jobs/{job_id}/items/{item_id}/capture", response_class=PlainTextResponse)
    def get_item_capture(job_id: str, item_id: int) -> str:
        log_path = ctx.ws.p("captures", job_id, f"item_{item_id}.log")
        if not log_path.exists():
            return "(No capture log recorded for this item yet.)"
        return log_path.read_text(encoding="utf-8", errors="replace")[-32000:]

    @app.post("/api/jobs/{job_id}/pause")
    def pause_job(job_id: str) -> dict[str, Any]:
        return {"job": ctx.jobs.pause_job(job_id)}

    @app.post("/api/jobs/{job_id}/resume")
    def resume_job(job_id: str) -> dict[str, Any]:
        return {"job": ctx.jobs.resume_job(job_id)}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        return {"job": ctx.jobs.cancel_job(job_id)}

    # ---- Alertas -----------------------------------------------------------
    @app.get("/api/alerts")
    def list_alerts(include_resolved: bool = False) -> dict[str, Any]:
        return {"alerts": ctx.alerts.list(include_resolved=include_resolved)}

    @app.post("/api/alerts/{alert_id}/resolve")
    def resolve_alert(alert_id: int) -> dict[str, Any]:
        ctx.alerts.resolve(alert_id)
        return {"ok": True}

    # ---- Biblioteca de Assets e Subsets ------------------------------------
    top_authors_cache: dict[str, Any] = {"ts": 0.0, "key": None, "authors": []}

    @app.get("/api/assets")
    def list_assets(
        platform: str | None = None,
        author: str | None = None,
        q: str | None = None,
        media_type: str | None = None,
        res_mode: str = Query(default="all"),  # all | below | above
        res_threshold: int = Query(default=256, ge=1, le=32768),
        limit: int = Query(default=60, ge=1, le=240),
        offset: int = Query(default=0, ge=0),
        include_authors: bool = Query(default=True),
    ) -> dict[str, Any]:
        base_wheres = ["a.status = 'active'"]
        base_params: list[Any] = []
        if media_type:
            base_wheres.append("a.media_type = ?")
            base_params.append(media_type)
        if platform:
            base_wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
            base_params.append(platform)
        if author:
            group = ctx.aliases.resolve_author_group(author)
            if len(group) > 1 or (group and group[0] != author.strip()):
                ph = ",".join("?" for _ in group)
                base_wheres.append(
                    f"EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND (ao.author IN ({ph}) OR ao.author LIKE ?))"
                )
                base_params.extend([*group, f"%{author}%"])
            else:
                base_wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author LIKE ?)")
                base_params.append(f"%{author}%")
        if q:
            base_wheres.append(
                "EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id "
                "AND (ao.tags LIKE ? OR ao.text LIKE ? OR ao.author LIKE ?))"
            )
            base_params.extend([f"%{q}%", f"%{q}%", f"%{q}%"])

        low_res_cond = (
            "(a.media_type = 'image' AND a.width IS NOT NULL AND a.height IS NOT NULL "
            "AND (a.width < ? OR a.height < ?))"
        )
        base_where_sql = " AND ".join(base_wheres)
        low_res_row = ctx.db.one(
            f"SELECT COUNT(*) AS n FROM assets a WHERE {base_where_sql} AND {low_res_cond}",
            [*base_params, res_threshold, res_threshold],
        ) or {"n": 0}

        wheres = list(base_wheres)
        params = list(base_params)
        if res_mode == "below":
            wheres.append(low_res_cond)
            params.extend([res_threshold, res_threshold])
        elif res_mode == "above":
            wheres.append(f"NOT {low_res_cond}")
            params.extend([res_threshold, res_threshold])

        where_sql = " AND ".join(wheres)
        total_row = ctx.db.one(f"SELECT COUNT(*) AS n FROM assets a WHERE {where_sql}", params) or {"n": 0}
        rows = ctx.db.query(
            f"""
            SELECT a.*,
              (SELECT COUNT(*) FROM asset_origins ao WHERE ao.asset_id=a.id) AS origin_count,
              (SELECT GROUP_CONCAT(DISTINCT ao.platform) FROM asset_origins ao WHERE ao.asset_id=a.id) AS platforms,
              (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS primary_platform,
              (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS primary_author
            FROM assets a
            WHERE {where_sql}
            ORDER BY a.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        )
        amap = ctx.aliases.alias_map()
        for r in rows:
            raw_a = r.get("primary_author")
            raw_p = r.get("primary_platform")
            canon = (
                amap.get((str(raw_p), str(raw_a))) or amap.get(("*", str(raw_a)))
                if raw_a
                else None
            )
            r["display_author"] = canon or raw_a
            r["alias_tree"] = canon

        authors: list[dict[str, Any]] = []
        if include_authors:
            now_ts = time.monotonic()
            cache_key = (total_row["n"] if not (platform or author or q or media_type or res_mode != "all") else None, len(amap))
            if (
                cache_key[0] is not None
                and top_authors_cache["key"] == cache_key
                and (now_ts - top_authors_cache["ts"]) < 5.0
            ):
                authors = top_authors_cache["authors"]
            else:
                raw_authors = ctx.db.query(
                    "SELECT a_o.platform, a_o.author, COUNT(DISTINCT a_o.asset_id) AS cnt "
                    "FROM asset_origins a_o JOIN assets a ON a.id = a_o.asset_id "
                    "WHERE a.status = 'active' AND a_o.author IS NOT NULL "
                    "GROUP BY a_o.platform, a_o.author"
                )
                grouped: dict[str, dict[str, Any]] = {}
                for ar in raw_authors:
                    raw_a = str(ar["author"])
                    plat = str(ar["platform"])
                    disp = amap.get((plat, raw_a)) or amap.get(("*", raw_a)) or raw_a
                    entry = grouped.setdefault(
                        disp,
                        {"author": disp, "platforms": set(), "raw_authors": set(), "count": 0},
                    )
                    entry["platforms"].add(plat)
                    entry["raw_authors"].add(raw_a)
                    entry["count"] += int(ar["cnt"])
                authors = sorted(
                    [
                        {
                            "author": g["author"],
                            "platform": ", ".join(sorted(g["platforms"])),
                            "count": g["count"],
                            "alias_count": len(g["raw_authors"]),
                        }
                        for g in grouped.values()
                    ],
                    key=lambda x: x["count"],
                    reverse=True,
                )[:80]
                if cache_key[0] is not None:
                    top_authors_cache.update({"ts": now_ts, "key": cache_key, "authors": authors})
        return {
            "total": total_row["n"],
            "low_res_count": low_res_row["n"],
            "res_threshold": res_threshold,
            "res_mode": res_mode,
            "can_undo": len(ctx.library_undo_stack) > 0,
            "items": rows,
            "top_authors": authors,
        }

    @app.post("/api/assets/delete")
    def delete_assets(body: AssetsDeleteBody) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        if body.asset_ids:
            clean_ids = [int(x) for x in body.asset_ids]
            placeholders = ",".join("?" for _ in clean_ids)
            rows = ctx.db.query(
                f"SELECT id, sha256, path, width, height FROM assets WHERE status='active' AND id IN ({placeholders})",
                clean_ids,
            )
        elif body.below_px is not None and int(body.below_px) > 0:
            thr = int(body.below_px)
            wheres = [
                "a.status = 'active'",
                "a.media_type = 'image'",
                "a.width IS NOT NULL",
                "a.height IS NOT NULL",
                "(a.width < ? OR a.height < ?)",
            ]
            params: list[Any] = [thr, thr]
            if body.platform:
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
                params.append(body.platform)
            if body.author:
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author LIKE ?)")
                params.append(f"%{body.author}%")
            if body.q:
                wheres.append(
                    "EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id "
                    "AND (ao.tags LIKE ? OR ao.text LIKE ? OR ao.author LIKE ?))"
                )
                params.extend([f"%{body.q}%", f"%{body.q}%", f"%{body.q}%"])
            rows = ctx.db.query(f"SELECT a.id, a.sha256, a.path, a.width, a.height FROM assets a WHERE {' AND '.join(wheres)}", params)
        else:
            raise HTTPException(400, "Provide asset_ids or below_px > 0")

        if not rows:
            return {"ok": True, "deleted_count": 0, "permanent": body.permanent, "can_undo": len(ctx.library_undo_stack) > 0}

        trash_dir = ctx.ws.p("sandbox", "library_trash")
        if not body.permanent:
            trash_dir.mkdir(parents=True, exist_ok=True)

        undo_batch: list[dict[str, Any]] = []
        deleted_count = 0

        for r in rows:
            aid = int(r["id"])
            src = Path(r["path"])
            txt_src = src.with_suffix(".txt")
            if body.permanent:
                src.unlink(missing_ok=True)
                if txt_src.exists():
                    txt_src.unlink(missing_ok=True)
                tpath = ctx.ingestor.thumb_path(str(r["sha256"]))
                tpath.unlink(missing_ok=True)
                ctx.db.execute(
                    "UPDATE seen_assets SET status='deleted', updated_at=? WHERE sha256=?",
                    (now_iso(), str(r["sha256"])),
                )
                ctx.db.execute("DELETE FROM assets WHERE id=?", (aid,))
                deleted_count += 1
            else:
                dst = trash_dir / f"{aid}_{src.name}"
                if src.exists():
                    shutil.move(str(src), str(dst))
                txt_dst: str | None = None
                if txt_src.exists():
                    td = dst.with_suffix(".txt")
                    shutil.move(str(txt_src), str(td))
                    txt_dst = str(td)
                ctx.db.execute("UPDATE assets SET status='deleted', path=? WHERE id=?", (str(dst), aid))
                ctx.db.execute(
                    "UPDATE seen_assets SET status='deleted', last_path=?, updated_at=? WHERE sha256=?",
                    (str(dst), now_iso(), str(r["sha256"])),
                )
                undo_batch.append({
                    "asset_id": aid,
                    "orig_path": str(src),
                    "trash_path": str(dst),
                    "orig_txt": str(txt_src) if txt_dst else None,
                    "trash_txt": txt_dst,
                })
                deleted_count += 1

        if undo_batch:
            ctx.library_undo_stack.append(undo_batch)
            if len(ctx.library_undo_stack) > 30:
                ctx.library_undo_stack.pop(0)

        ctx.ingestor.write_global_state()
        return {
            "ok": True,
            "deleted_count": deleted_count,
            "permanent": body.permanent,
            "can_undo": len(ctx.library_undo_stack) > 0,
        }

    @app.post("/api/assets/undo")
    def undo_delete_assets() -> dict[str, Any]:
        if not ctx.library_undo_stack:
            return {"ok": False, "restored_count": 0, "can_undo": False}
        batch = ctx.library_undo_stack.pop()
        restored = 0
        for entry in batch:
            aid = int(entry["asset_id"])
            orig = Path(entry["orig_path"])
            trash = Path(entry["trash_path"])
            orig.parent.mkdir(parents=True, exist_ok=True)
            if trash.exists():
                shutil.move(str(trash), str(orig))
            if entry.get("trash_txt") and entry.get("orig_txt"):
                tt = Path(entry["trash_txt"])
                ot = Path(entry["orig_txt"])
                if tt.exists():
                    shutil.move(str(tt), str(ot))
            ctx.db.execute("UPDATE assets SET status='active', path=? WHERE id=?", (str(orig), aid))
            ctx.db.execute(
                "UPDATE seen_assets SET status='active', last_path=?, updated_at=? "
                "WHERE sha256=(SELECT sha256 FROM assets WHERE id=?)",
                (str(orig), now_iso(), aid),
            )
            restored += 1
        ctx.ingestor.write_global_state()
        return {"ok": True, "restored_count": restored, "can_undo": len(ctx.library_undo_stack) > 0}

    @app.post("/api/assets/optimize")
    def optimize_library_assets(body: AssetsOptimizeBody) -> dict[str, Any]:
        """On-demand pure-pixel flatten, metadata strip, and optional downscale/compress
        for images already stored in `library/` (never touches `.psd` or animations).
        """
        if body.asset_ids:
            clean_ids = [int(x) for x in body.asset_ids]
            placeholders = ",".join("?" for _ in clean_ids)
            rows = ctx.db.query(
                f"SELECT id, sha256, path, ext, size_bytes, width, height FROM assets "
                f"WHERE status='active' AND media_type='image' AND id IN ({placeholders})",
                clean_ids,
            )
        else:
            wheres = ["a.status = 'active'", "a.media_type = 'image'"]
            params: list[Any] = []
            if body.platform:
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
                params.append(body.platform)
            if body.author:
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author LIKE ?)")
                params.append(f"%{body.author}%")
            if body.q:
                wheres.append(
                    "EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id "
                    "AND (ao.tags LIKE ? OR ao.text LIKE ? OR ao.author LIKE ?))"
                )
                params.extend([f"%{body.q}%", f"%{body.q}%", f"%{body.q}%"])
            low_res_cond = "(a.width IS NOT NULL AND a.height IS NOT NULL AND (a.width < ? OR a.height < ?))"
            if body.res_mode == "below":
                wheres.append(low_res_cond)
                params.extend([body.res_threshold, body.res_threshold])
            elif body.res_mode == "above":
                wheres.append(f"NOT {low_res_cond}")
                params.extend([body.res_threshold, body.res_threshold])
            rows = ctx.db.query(
                f"SELECT a.id, a.sha256, a.path, a.ext, a.size_bytes, a.width, a.height "
                f"FROM assets a WHERE {' AND '.join(wheres)} ORDER BY a.id DESC",
                params,
            )

        cfg = {
            "enabled": True,
            "only_above_px": max(0, int(body.only_above_px or 0)),
            "only_above_mb": max(0.0, float(body.only_above_mb or 0.0)),
            "max_dimension_px": max(0, int(body.max_dimension_px or 0)),
            "format": body.format or "keep",
            "quality": max(40, min(100, int(body.quality or 88))),
            "alpha_mode": body.alpha_mode or "preserve",
            "flatten_layers": bool(body.flatten_layers),
        }

        scanned = len(rows)
        optimized = 0
        skipped = 0
        saved_bytes = 0

        for r in rows:
            aid = int(r["id"])
            old_sha = str(r["sha256"])
            src = Path(r["path"])
            if not src.exists() or src.suffix.lower() == ".psd":
                skipped += 1
                continue

            opt = optimize_image_file(src, cfg)
            if not opt.changed:
                skipped += 1
                continue

            new_path = opt.path
            new_sha = sha256_file(new_path)
            saved_bytes += max(0, opt.orig_bytes - opt.new_bytes)
            optimized += 1

            # Check if the pure-pixel result collides with another existing deduplicated asset
            dup = ctx.db.one("SELECT id, path FROM assets WHERE sha256=? AND id != ?", (new_sha, aid))
            if dup:
                dup_id = int(dup["id"])
                ctx.db.execute("UPDATE OR IGNORE asset_origins SET asset_id=? WHERE asset_id=?", (dup_id, aid))
                ctx.db.execute("DELETE FROM assets WHERE id=?", (aid,))
                if str(new_path) != str(dup["path"]):
                    new_path.unlink(missing_ok=True)
                old_thumb = ctx.ingestor.thumb_path(old_sha)
                old_thumb.unlink(missing_ok=True)
                continue

            w, h = opt.new_size or (r["width"], r["height"])
            try:
                w, h = ctx.ingestor._probe_and_thumb(new_path, "image", new_sha)
            except Exception:
                pass
            if new_sha != old_sha:
                old_thumb = ctx.ingestor.thumb_path(old_sha)
                old_thumb.unlink(missing_ok=True)

            ctx.db.execute(
                """
                UPDATE assets
                SET sha256=?, path=?, ext=?, size_bytes=?, width=?, height=?
                WHERE id=?
                """,
                (new_sha, str(new_path), new_path.suffix.lower(), opt.new_bytes, w, h, aid),
            )

        if optimized > 0:
            ctx.ingestor.write_global_state()

        return {
            "ok": True,
            "scanned": scanned,
            "optimized": optimized,
            "skipped": skipped,
            "saved_bytes": saved_bytes,
        }

    @app.get("/api/assets/{asset_id}")
    def get_asset(asset_id: int) -> dict[str, Any]:
        row = ctx.db.one("SELECT * FROM assets WHERE id=?", (asset_id,))
        if not row:
            raise HTTPException(404, "Asset not found")
        row["origins"] = ctx.db.query("SELECT * FROM asset_origins WHERE asset_id=? ORDER BY id ASC", (asset_id,))
        return row

    @app.get("/api/assets/{asset_id}/thumb")
    def get_asset_thumb(asset_id: int):
        row = ctx.db.one("SELECT sha256, path, media_type FROM assets WHERE id=?", (asset_id,))
        if not row:
            raise HTTPException(404, "Asset not found")
        tpath = ctx.ingestor.thumb_path(row["sha256"])
        if tpath.exists():
            return FileResponse(tpath, media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})
        p = Path(row["path"])
        if p.exists() and row["media_type"] == "image":
            try:
                ctx.ingestor._probe_and_thumb(p, "image", row["sha256"])
                if tpath.exists():
                    return FileResponse(tpath, media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})
            except Exception:
                pass
            return FileResponse(p, headers={"Cache-Control": "public, max-age=3600"})
        raise HTTPException(404, "Thumbnail unavailable")

    @app.get("/api/assets/{asset_id}/file")
    def get_asset_file(asset_id: int):
        row = ctx.db.one("SELECT path FROM assets WHERE id=?", (asset_id,))
        if not row or not Path(row["path"]).exists():
            raise HTTPException(404, "File not found on disk")
        return FileResponse(Path(row["path"]))

    # ---- Models & Environments (Standalone Config / Inspection) ------------
    @app.get("/api/models/catalog")
    def get_models_catalog() -> dict[str, Any]:
        return ctx.models.get_catalog()

    @app.post("/api/models/catalog")
    def add_catalog_model(body: ModelCreateBody) -> dict[str, Any]:
        model = ctx.models.add_model(body.model_dump())
        return {"model": model}

    @app.patch("/api/models/catalog/{model_id}")
    def update_catalog_model(model_id: str, body: ModelPatchBody) -> dict[str, Any]:
        try:
            model = ctx.models.update_model(model_id, body.model_dump())
            return {"model": model}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/api/models/catalog/{model_id}")
    def delete_catalog_model(model_id: str) -> dict[str, Any]:
        try:
            ctx.models.delete_model(model_id)
            return {"ok": True}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.patch("/api/models/optional-tools")
    def update_optional_tools(body: OptionalToolsBody) -> dict[str, Any]:
        return ctx.models.update_optional_tools(body.model_dump())

    @app.post("/api/models/fsr/install")
    def install_fsr_binary(request: Request, async_mode: bool = Query(default=False)) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            if async_mode:
                task, dedup = ctx.concurrency.submit(
                    kind="fsr_install",
                    resource_class="io",
                    fn=lambda _tc: install_fsr_cli(ctx.ws),
                    priority=PRIORITY_INTERACTIVE,
                    source=source,
                    idempotency_key="fsr_install",
                    payload={"tool": "FidelityFX_CLI"},
                )
                return {"ok": True, "async": True, "deduplicated": dedup, "task": task}
            task, res = ctx.concurrency.run_sync(
                kind="fsr_install",
                resource_class="io",
                fn=lambda _tc: install_fsr_cli(ctx.ws),
                priority=PRIORITY_INTERACTIVE,
                source=source,
                idempotency_key="fsr_install",
                payload={"tool": "FidelityFX_CLI"},
                timeout=120.0,
            )
            return {"install": res, "task_id": task["id"], **ctx.models.get_catalog()}
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except Exception as exc:
            raise HTTPException(400, str(exc))

    # ---- Unified Concurrency Control Plane (Tasks & GPU Leases) ------------
    @app.get("/api/concurrency/status", tags=["agent", "concurrency"])
    def concurrency_status() -> dict[str, Any]:
        return ctx.concurrency.status()

    @app.get("/api/concurrency/config", tags=["agent", "concurrency"])
    def concurrency_get_config() -> dict[str, Any]:
        return ctx.concurrency.get_config()

    @app.patch("/api/concurrency/config", tags=["agent", "concurrency"])
    def concurrency_patch_config(body: ConcurrencyConfigPatchBody) -> dict[str, Any]:
        return ctx.concurrency.reconfigure(
            cpu_workers=body.cpu_workers,
            gpu_preferred=body.gpu_preferred,
            ram_reserve_mb=body.ram_reserve_mb,
            persist=True,
        )

    @app.get("/api/tasks", tags=["agent", "concurrency"])
    def list_tasks(
        status: str | None = None,
        kind: str | None = None,
        resource_class: str | None = None,
        source: str | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        items = ctx.concurrency.list_tasks(
            status=status,
            kind=kind,
            resource_class=resource_class,
            source=source,
            limit=limit,
        )
        return {"total": len(items), "items": items}

    @app.get("/api/tasks/{task_id}", tags=["agent", "concurrency"])
    def get_task(task_id: str) -> dict[str, Any]:
        task = ctx.concurrency.get_task(task_id)
        if not task:
            raise HTTPException(404, f"Task {task_id} not found")
        return {"task": task}

    @app.post("/api/tasks/{task_id}/cancel", tags=["agent", "concurrency"])
    def cancel_task(task_id: str) -> dict[str, Any]:
        task = ctx.concurrency.cancel(task_id)
        if not task:
            raise HTTPException(404, f"Task {task_id} not found")
        if task.get("kind") == "prefly_scan":
            ctx.prefly.stop_scan()
        return {"task": task}

    @app.get("/api/gpu/leases", tags=["agent", "concurrency"])
    def list_gpu_leases(active_only: bool = Query(default=True)) -> dict[str, Any]:
        return {"leases": ctx.concurrency.gpu.list_leases(active_only=active_only)}

    # ---- Classical ML & Perceptual Hashing (CPU Pool) ----------------------
    def _resolve_classical_paths(asset_ids: list[int] | None, paths: list[str] | None, limit: int = 500) -> list[Path]:
        raw: list[str | Path] = []
        for aid in asset_ids or []:
            row = ctx.db.one("SELECT path FROM assets WHERE id=?", (int(aid),))
            if row:
                raw.append(str(row["path"]))
        for p in paths or []:
            raw.append(p)
        files = collect_image_files(raw, limit=limit)
        if not files:
            raise ValueError("No valid image files resolved from asset_ids/paths.")
        return files

    @app.get("/api/classical/status", tags=["agent", "classical"])
    def classical_status() -> dict[str, Any]:
        return ctx.classical_ml.status()

    @app.post("/api/classical/random-forest/train", tags=["agent", "classical"])
    def classical_rf_train(body: ClassicalTrainBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            _, res = ctx.concurrency.run_sync(
                kind="classical_rf_train",
                resource_class="cpu",
                fn=lambda _tc: ctx.classical_ml.train_random_forest(
                    dataset_dir=Path(body.dataset_dir) if body.dataset_dir else None,
                    samples=body.samples,
                    n_estimators=body.n_estimators,
                    max_depth=body.max_depth,
                    max_per_class=body.max_per_class,
                ),
                priority=PRIORITY_NORMAL,
                source=source,
                idempotency_key="classical_train:random-forest",
                payload={"dataset_dir": body.dataset_dir},
                timeout=180.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/classical/random-forest/predict", tags=["agent", "classical"])
    def classical_rf_predict(body: ClassicalPredictBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            files = _resolve_classical_paths(body.asset_ids, body.paths, limit=body.limit)
            prof = get_resource_profile("random-forest-classifier:predict")
            dec = ctx.concurrency.select_backend(
                "random-forest-classifier:predict",
                profile=prof,
                n_items=len(files),
                device=body.device,
                force_backend=body.backend,
            )
            rc = "gpu" if dec.backend == "gpu" else "cpu"
            _, res = ctx.concurrency.run_sync(
                kind="classical_rf_predict",
                resource_class=rc,
                fn=lambda _tc: ctx.classical_ml.predict_random_forest(files, backend_decision=dec),
                priority=PRIORITY_INTERACTIVE,
                source=source,
                payload={"count": len(files)},
                profile=prof,
                backend_decision=dec,
                timeout=120.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ResourceBudgetError, BackendUnavailableError) as exc:
            raise HTTPException(503, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/classical/knn/train", tags=["agent", "classical"])
    def classical_knn_train(body: ClassicalTrainBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            _, res = ctx.concurrency.run_sync(
                kind="classical_knn_train",
                resource_class="cpu",
                fn=lambda _tc: ctx.classical_ml.train_knn(
                    dataset_dir=Path(body.dataset_dir) if body.dataset_dir else None,
                    samples=body.samples,
                    n_neighbors=body.n_neighbors,
                    metric=body.metric,
                    max_per_class=body.max_per_class,
                ),
                priority=PRIORITY_NORMAL,
                source=source,
                idempotency_key="classical_train:knn",
                payload={"dataset_dir": body.dataset_dir},
                timeout=180.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/classical/knn/predict", tags=["agent", "classical"])
    def classical_knn_predict(body: ClassicalPredictBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            files = _resolve_classical_paths(body.asset_ids, body.paths, limit=body.limit)
            prof = get_resource_profile("knn-embedding-classifier:predict")
            dec = ctx.concurrency.select_backend(
                "knn-embedding-classifier:predict",
                profile=prof,
                n_items=len(files),
                device=body.device,
                force_backend=body.backend,
            )
            rc = "gpu" if dec.backend == "gpu" else "cpu"
            _, res = ctx.concurrency.run_sync(
                kind="classical_knn_predict",
                resource_class=rc,
                fn=lambda _tc: ctx.classical_ml.predict_knn(files, backend_decision=dec),
                priority=PRIORITY_INTERACTIVE,
                source=source,
                payload={"count": len(files)},
                profile=prof,
                backend_decision=dec,
                timeout=120.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ResourceBudgetError, BackendUnavailableError) as exc:
            raise HTTPException(503, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/classical/isolation-forest/train", tags=["agent", "classical"])
    def classical_iforest_train(body: ClassicalTrainBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            raw_inputs: list[str | Path] = []
            if body.dataset_dir:
                raw_inputs.append(body.dataset_dir)
            if body.paths:
                raw_inputs.extend(body.paths)
            files = collect_image_files(raw_inputs, limit=max(50, body.max_per_class * 4))
            _, res = ctx.concurrency.run_sync(
                kind="classical_iforest_train",
                resource_class="cpu",
                fn=lambda _tc: ctx.classical_ml.train_isolation_forest(
                    image_paths=files,
                    contamination=body.contamination,
                    n_estimators=body.n_estimators,
                ),
                priority=PRIORITY_NORMAL,
                source=source,
                idempotency_key="classical_train:isolation-forest",
                payload={"count": len(files)},
                timeout=180.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/classical/isolation-forest/predict", tags=["agent", "classical"])
    def classical_iforest_predict(body: ClassicalPredictBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            files = _resolve_classical_paths(body.asset_ids, body.paths, limit=body.limit)
            prof = get_resource_profile("isolation-forest-anomaly:predict")
            dec = ctx.concurrency.select_backend(
                "isolation-forest-anomaly:predict",
                profile=prof,
                n_items=len(files),
                device=body.device,
                force_backend=body.backend,
            )
            _, res = ctx.concurrency.run_sync(
                kind="classical_iforest_predict",
                resource_class="cpu",
                fn=lambda _tc: ctx.classical_ml.predict_isolation_forest(files, backend_decision=dec),
                priority=PRIORITY_INTERACTIVE,
                source=source,
                payload={"count": len(files)},
                profile=prof,
                backend_decision=dec,
                timeout=120.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ResourceBudgetError, BackendUnavailableError) as exc:
            raise HTTPException(503, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/classical/phash", tags=["agent", "classical"])
    def classical_phash(body: ClassicalPhashBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        try:
            files = _resolve_classical_paths(body.asset_ids, body.paths, limit=body.limit)
            _, res = ctx.concurrency.run_sync(
                kind="classical_phash",
                resource_class="cpu",
                fn=lambda _tc: ctx.classical_ml.compute_phash(
                    files,
                    hash_size=body.hash_size,
                    hamming_threshold=body.hamming_threshold,
                    cluster_duplicates=body.cluster_duplicates,
                ),
                priority=PRIORITY_INTERACTIVE,
                source=source,
                payload={"count": len(files)},
                timeout=120.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    # ---- External Models & Providers (Standalone Config / Testing) ---------
    @app.get("/api/providers")
    def list_providers() -> dict[str, Any]:
        return ctx.providers.list_providers()

    @app.post("/api/providers")
    def add_provider(body: ProviderCreateBody) -> dict[str, Any]:
        return {"provider": ctx.providers.add_provider(body.model_dump())}

    @app.patch("/api/providers/{provider_id}")
    def update_provider(provider_id: str, body: ProviderPatchBody) -> dict[str, Any]:
        try:
            return {"provider": ctx.providers.update_provider(provider_id, body.model_dump())}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/api/providers/{provider_id}")
    def delete_provider(provider_id: str) -> dict[str, Any]:
        try:
            ctx.providers.delete_provider(provider_id)
            return {"ok": True}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/providers/{provider_id}/test")
    def test_provider(provider_id: str) -> dict[str, Any]:
        try:
            return ctx.providers.test_provider(provider_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    # ---- Pre-Fly Slop Triage -----------------------------------------------
    @app.get("/api/prefly/status")
    def prefly_status() -> dict[str, Any]:
        return ctx.prefly.status()

    @app.post("/api/prefly/run")
    def prefly_run(body: PreFlyRunBody) -> dict[str, Any]:
        try:
            return ctx.prefly.start_scan(
                models=body.models,
                platform=body.platform,
                author=body.author,
                batch_size=body.batch_size,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/prefly/stop")
    def prefly_stop() -> dict[str, Any]:
        return ctx.prefly.stop_scan()

    @app.get("/api/prefly/results")
    def prefly_results(
        category: str | None = None,
        filter_mode: str = Query(default="slop"),
        eval_split: str | None = Query(default=None),
        limit: int = Query(default=300, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        return ctx.prefly.get_results(
            category=category,
            filter_mode=filter_mode,
            eval_split=eval_split,
            limit=limit,
            offset=offset,
        )

    @app.post("/api/prefly/quarantine")
    def prefly_quarantine(body: PreFlyQuarantineBody) -> dict[str, Any]:
        if not body.asset_ids:
            raise HTTPException(400, "No asset_ids provided")
        return ctx.prefly.quarantine_assets(body.asset_ids, body.category_overrides)

    @app.post("/api/prefly/mark-art")
    def prefly_mark_art(body: PreFlyQuarantineBody) -> dict[str, Any]:
        if not body.asset_ids:
            raise HTTPException(400, "No asset_ids provided")
        return ctx.prefly.mark_not_slop(body.asset_ids)

    @app.post("/api/prefly/undo")
    def prefly_undo() -> dict[str, Any]:
        return ctx.prefly.undo_last_action()

    # ---- Pre-Fly Lab: Local VLM Dataset Analysis & Model Train/Tune --------
    @app.get("/api/prefly/lab/status")
    def prefly_lab_status() -> dict[str, Any]:
        return ctx.prefly_lab.status()

    @app.post("/api/prefly/lab/analyze")
    def prefly_lab_analyze(body: PreFlyVlmAnalyzeBody) -> dict[str, Any]:
        try:
            return ctx.prefly_lab.start_vlm_analysis(
                provider_id=body.provider_id,
                model_override=body.model_override,
                overwrite=body.overwrite,
                max_images=body.max_images,
                secondary_threshold=body.secondary_threshold,
                concurrency=body.concurrency,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/prefly/lab/train")
    def prefly_lab_train(body: PreFlyTrainBody) -> dict[str, Any]:
        try:
            return ctx.prefly_lab.start_training(
                models=body.models,
                mode=body.mode,
                epochs=body.epochs,
                lr=body.lr,
                dropout=body.dropout,
                use_vlm_multilabel=body.use_vlm_multilabel,
                batch_size=body.batch_size,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/prefly/lab/analyze/stop")
    def prefly_lab_analyze_stop() -> dict[str, Any]:
        return ctx.prefly_lab.stop_vlm_analysis()

    @app.post("/api/prefly/lab/train/stop")
    def prefly_lab_train_stop() -> dict[str, Any]:
        return ctx.prefly_lab.stop_training()

    @app.get("/api/subsets")
    def list_subsets() -> dict[str, Any]:
        return {"subsets": ctx.ingestor.list_subsets()}

    @app.post("/api/subsets")
    def create_subset(body: SubsetBody) -> dict[str, Any]:
        ids = list(body.asset_ids)
        if not ids and body.filters:
            # Permite salvar filtro inteiro como subset
            wheres = ["a.status='active'"]
            params: list[Any] = []
            if body.filters.get("platform"):
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
                params.append(body.filters["platform"])
            if body.filters.get("author"):
                wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author LIKE ?)")
                params.append(f"%{body.filters['author']}%")
            res_mode = body.filters.get("res_mode")
            res_thr = int(body.filters.get("res_threshold") or 0)
            if res_thr > 0 and res_mode in ("below", "above"):
                cond = "(a.media_type='image' AND a.width IS NOT NULL AND a.height IS NOT NULL AND (a.width < ? OR a.height < ?))"
                wheres.append(cond if res_mode == "below" else f"NOT {cond}")
                params.extend([res_thr, res_thr])
            rows = ctx.db.query(f"SELECT a.id FROM assets a WHERE {' AND '.join(wheres)}", params)
            ids = [int(r["id"]) for r in rows]
        return {"subset": ctx.ingestor.save_subset(body.name, ids, body.description, body.filters)}

    @app.post("/api/subsets/random-split")
    def random_split_subsets(body: RandomSplitBody) -> dict[str, Any]:
        try:
            return ctx.ingestor.random_split_into_subsets(
                name_prefix=body.name_prefix,
                n_splits=body.n_splits,
                seed=body.seed,
                author=body.author,
                platform=body.platform,
                asset_ids=body.asset_ids,
                move_to_subfolders=body.move_to_subfolders,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    # ---- Artist Aliases (Árvore Virtual) -----------------------------------
    @app.get("/api/aliases")
    def list_aliases() -> dict[str, Any]:
        return {"entities": ctx.aliases.list_entities()}

    @app.post("/api/aliases")
    def upsert_alias(body: AliasUpsertBody) -> dict[str, Any]:
        try:
            ent = ctx.aliases.upsert_entity(
                canonical_name=body.canonical_name,
                aliases=[a.model_dump() for a in body.aliases],
                notes=body.notes,
            )
            return {"entity": ent}
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.delete("/api/aliases/{alias_id}")
    def delete_alias(alias_id: int) -> dict[str, Any]:
        ctx.aliases.delete_alias(alias_id)
        return {"ok": True}

    @app.delete("/api/aliases/entity/{entity_id}")
    def delete_alias_entity(entity_id: int) -> dict[str, Any]:
        ctx.aliases.delete_entity(entity_id)
        return {"ok": True}

    @app.get("/api/aliases/suggestions")
    def alias_suggestions() -> dict[str, Any]:
        return {"suggestions": ctx.aliases.suggest_aliases()}

    # ---- Watermark QA & Directory Cleaning ---------------------------------
    @app.get("/api/watermark/directories")
    def watermark_directories() -> dict[str, Any]:
        return ctx.watermark_qa.list_directories()

    @app.get("/api/watermark/list")
    def watermark_list() -> dict[str, Any]:
        return ctx.watermark_qa.list_previews()

    @app.post("/api/watermark/preview")
    def watermark_preview(body: WatermarkPreviewBody) -> dict[str, Any]:
        try:
            return ctx.watermark_qa.run_preview(
                paths=body.paths,
                directories=body.directories,
                author=body.author,
                limit=body.limit,
                conf=body.conf,
                pad=body.pad,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/watermark/apply")
    def watermark_apply(body: WatermarkApplyBody) -> dict[str, Any]:
        try:
            return ctx.watermark_qa.start_apply_directories(
                directories=body.directories,
                conf=body.conf,
                pad=body.pad,
                output_mode=body.output_mode,
                sample_count=body.sample_count,
                recursive=body.recursive,
                max_images=body.max_images,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/watermark/apply/status")
    def watermark_apply_status() -> dict[str, Any]:
        return ctx.watermark_qa.apply_status()

    @app.get("/api/watermark/file/{filename}")
    def watermark_file(filename: str):
        try:
            p = ctx.watermark_qa.resolve_file(filename)
            return FileResponse(p)
        except FileNotFoundError:
            raise HTTPException(404, "Preview file not found")

    # ---- Coverage Analytics, 3-Level Dedup & Configurable Pipeline ---------
    @app.get("/api/analytics/coverage")
    def analytics_coverage() -> dict[str, Any]:
        return compute_coverage(ctx.db, ctx.aliases)

    @app.post("/api/dedup/3level")
    def dedup_3level(body: Dedup3LevelBody) -> dict[str, Any]:
        from .dedup import find_duplicates_3level

        wheres = ["a.status = 'active'", "a.media_type = 'image'"]
        params: list[Any] = []
        if body.author:
            group = ctx.aliases.resolve_author_group(body.author)
            ph = ",".join("?" for _ in group)
            wheres.append(f"EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author IN ({ph}))")
            params.extend(group)
        if body.subset_name:
            wheres.append("a.subset_name = ?")
            params.append(body.subset_name)
        rows = ctx.db.query(
            f"SELECT a.id, a.path FROM assets a WHERE {' AND '.join(wheres)} ORDER BY a.id ASC LIMIT ?",
            [*params, max(2, min(500, int(body.limit)))],
        )
        return find_duplicates_3level(
            rows,
            phash_max_dist=body.phash_max_dist,
            ssim_confirm_threshold=body.ssim_confirm_threshold,
        )

    @app.get("/api/pipeline/presets")
    def pipeline_presets() -> dict[str, Any]:
        return ctx.pipeline.get_presets()

    @app.get("/api/pipeline/runs")
    def pipeline_runs() -> dict[str, Any]:
        return {"runs": ctx.pipeline.list_runs()}

    @app.post("/api/pipeline/run")
    def pipeline_run(body: PipelineRunBody) -> dict[str, Any]:
        return ctx.pipeline.start_run(body.model_dump())

    @app.get("/api/pipeline/runs/{run_id}")
    def pipeline_run_get(run_id: str) -> dict[str, Any]:
        try:
            return ctx.pipeline.get_run(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/pipeline/runs/{run_id}/retry")
    def pipeline_run_retry(run_id: str) -> dict[str, Any]:
        try:
            return ctx.pipeline.retry_failed(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/pipeline/review/approve")
    def pipeline_review_approve(body: PipelineApproveBody) -> dict[str, Any]:
        return ctx.pipeline.approve_review(body.asset_ids, body.stage_id)

    # ---- Agent-Callable Vision Models, Self-Test & VLM Inference -----------
    @app.get("/api/models/callable", tags=["agent", "models"])
    def models_callable() -> dict[str, Any]:
        items = ctx.model_runner.list_models()
        return {
            "total": len(items),
            "ready_count": sum(1 for x in items if x["ready"]),
            "models": items,
        }

    @app.post("/api/models/selftest", tags=["agent", "models"])
    def models_selftest(body: ModelSelftestBody) -> dict[str, Any]:
        return ctx.model_runner.selftest(mode=body.mode, model_ids=body.model_ids, device=body.device)

    @app.post("/api/models/{model_id}/invoke", tags=["agent", "models"])
    def models_invoke(model_id: str, body: ModelInvokeBody) -> dict[str, Any]:
        try:
            return ctx.model_runner.invoke(
                model_id,
                asset_id=body.asset_id,
                path=body.path,
                device=body.device,
                limit=body.limit,
                recursive=body.recursive,
                extra_args=body.extra_args,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/providers/{provider_id}/infer", tags=["agent", "providers"])
    def provider_infer(provider_id: str, body: ProviderInferBody) -> dict[str, Any]:
        try:
            pid = None if provider_id == "auto" else provider_id
            return ctx.model_runner.infer_vlm_provider(
                provider_id=pid,
                prompt=body.prompt,
                asset_id=body.asset_id,
                path=body.path,
                model_override=body.model_override,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    # ---- Multimodal DAG (4 Axes), Smart Crop, Lineage, Review Queue & Eval GT ----
    @app.get("/api/vision/pool/status", tags=["agent", "vision"])
    def vision_pool_status() -> dict[str, Any]:
        return ctx.vram_pool.status()

    @app.post("/api/vision/pool/unload", tags=["agent", "vision"])
    def vision_pool_unload() -> dict[str, Any]:
        return ctx.vram_pool.unload()

    @app.post("/api/vision/classify", tags=["agent", "vision"])
    def vision_multimodal_classify(body: MultimodalClassifyBody) -> dict[str, Any]:
        try:
            return ctx.multimodal.classify_asset(
                asset_id=body.asset_id,
                path=body.path,
                dataset_profile=body.dataset_profile,
                target_resolution=body.target_resolution,
                min_crop_px=body.min_crop_px,
                upscale_mode=body.upscale_mode,
                min_resolution_px=body.min_resolution_px,
                min_quality_score=body.min_quality_score,
                tau_low=body.tau_low,
                tau_high=body.tau_high,
                enable_hydra=body.enable_hydra,
                enable_spatial_routing=body.enable_spatial_routing,
                enable_smart_crop=body.enable_smart_crop,
                enable_vlm_arbitration=body.enable_vlm_arbitration,
                use_resident_pool=body.use_resident_pool,
                device=body.device,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/retention/purge", tags=["agent", "retention"])
    def retention_purge(body: RetentionPurgeBody) -> dict[str, Any]:
        try:
            return ctx.retention.purge_to_tombstone(
                body.asset_ids,
                category=body.category,
                reason=body.reason,
                policy_name=body.policy_name,
                allow_delete=body.allow_delete,
                actor=body.actor,
            )
        except PermissionError as exc:
            raise HTTPException(403, str(exc))

    @app.post("/api/retention/purge-expired", tags=["agent", "retention"])
    def retention_purge_expired(body: RetentionExpiredBody) -> dict[str, Any]:
        try:
            return ctx.retention.purge_expired_discarded(
                category=body.category,
                retention_days=body.retention_days,
                allow_delete=body.allow_delete,
                actor=body.actor,
            )
        except PermissionError as exc:
            raise HTTPException(403, str(exc))

    @app.post("/api/eval/splits/build", tags=["agent", "eval"])
    def eval_build_splits(body: EvalBuildSplitsBody) -> dict[str, Any]:
        try:
            return ctx.eval_gt.build_splits(
                total_sample_clusters=body.total_sample_clusters,
                phash_threshold=body.phash_threshold,
                seed=body.seed,
            )
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/eval/ground-truth", tags=["agent", "eval"])
    def eval_list_ground_truth(split: str = "", unlabeled_only: bool = False, limit: int = 100) -> dict[str, Any]:
        return ctx.eval_gt.list_ground_truth(split=split, unlabeled_only=unlabeled_only, limit=limit)

    @app.post("/api/eval/ground-truth/label", tags=["agent", "eval"])
    def eval_save_label(body: EvalLabelBody) -> dict[str, Any]:
        try:
            return {"ok": True, "item": ctx.eval_gt.save_label(**body.model_dump())}
        except KeyError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/smart-crop/propose", tags=["agent", "smart-crop"])
    def smart_crop_propose(body: SmartCropProposeBody) -> dict[str, Any]:
        try:
            target = ctx.model_runner.resolve_target_path(asset_id=body.asset_id, path=body.path)
            return ctx.regions.propose_smart_crop(
                target,
                target_resolution=body.target_resolution,
                min_crop_px=body.min_crop_px,
                upscale_mode=body.upscale_mode,
                max_interior_text_ratio=body.max_interior_text_ratio,
                use_sam_hq=body.use_sam_hq,
                device=body.device,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/smart-crop/decide", tags=["agent", "smart-crop"])
    def smart_crop_decide(body: SmartCropDecideBody) -> dict[str, Any]:
        try:
            return ctx.lineage.decide_smart_crop_review(
                asset_id=body.asset_id,
                action=body.action,
                crop_xyxy=body.crop_xyxy,
                target_resolution=body.target_resolution,
                upscale_mode=body.upscale_mode,
                resolved_by=body.resolved_by,
                notes=body.notes,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/assets/{asset_id}/versions", tags=["agent", "lineage"])
    def asset_versions(asset_id: int) -> dict[str, Any]:
        try:
            return ctx.lineage.get_lineage(asset_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/assets/{asset_id}/rollback", tags=["agent", "lineage"])
    def asset_rollback(asset_id: int, body: RollbackVersionBody) -> dict[str, Any]:
        try:
            return ctx.lineage.rollback_version(
                asset_id=asset_id,
                target_sha256=body.target_sha256,
                approved_by=body.approved_by,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/review-queue", tags=["agent", "review"])
    def review_queue_list(status: str = "pending", kind: str = "", limit: int = 100, offset: int = 0) -> dict[str, Any]:
        return ctx.lineage.list_review_queue(status=status, kind=kind, limit=limit, offset=offset)

    @app.post("/api/review-queue/resolve", tags=["agent", "review"])
    def review_queue_resolve(body: ReviewResolveBody) -> dict[str, Any]:
        try:
            return ctx.lineage.resolve_review_item(**body.model_dump())
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/upscale/engines", tags=["agent", "upscale"])
    def upscale_engines() -> dict[str, Any]:
        return {"engines": ctx.upscaler.list_engines()}

    @app.post("/api/upscale", tags=["agent", "upscale"])
    def upscale_run(body: UpscaleBody, request: Request) -> dict[str, Any]:
        source = request.headers.get("x-curator-source", "ui")
        rc = "external" if body.engine in ("fsr-1.0", "fsr-vulkan-placebo") else "cpu"
        try:
            target = ctx.model_runner.resolve_target_path(asset_id=body.asset_id, path=body.path)
            out_dir = Path(body.output_dir).expanduser() if body.output_dir else None
            _, res = ctx.concurrency.run_sync(
                kind="upscale_image",
                resource_class=rc,
                fn=lambda _tc: ctx.upscaler.upscale_image(
                    target,
                    engine=body.engine,
                    scale=body.scale,
                    resize_x=body.resize_x,
                    resize_y=body.resize_y,
                    sharpness=body.sharpness,
                    color_boost=body.color_boost,
                    output_dir=out_dir,
                ),
                priority=PRIORITY_INTERACTIVE,
                source=source,
                payload={"engine": body.engine, "target": str(target)},
                timeout=130.0,
            )
            return res
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))
        except RuntimeError as exc:
            raise HTTPException(424, str(exc))

    @app.get("/api/metagroups/presets", tags=["agent", "metagroups"])
    def metagroups_presets() -> dict[str, Any]:
        return ctx.metagroups.list_presets()

    @app.post("/api/metagroups/rules", tags=["agent", "metagroups"])
    def metagroups_save_rule(body: MetagroupRuleSaveBody) -> dict[str, Any]:
        try:
            return ctx.metagroups.save_rule(**body.model_dump())
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.delete("/api/metagroups/rules/{rule_id}", tags=["agent", "metagroups"])
    def metagroups_delete_rule(rule_id: str) -> dict[str, Any]:
        return ctx.metagroups.delete_rule(rule_id)

    @app.post("/api/metagroups/query", tags=["agent", "metagroups"])
    def metagroups_query(body: MetagroupQueryBody) -> dict[str, Any]:
        try:
            return ctx.metagroups.query(**body.model_dump())
        except KeyError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/metagroups/apply", tags=["agent", "metagroups"])
    def metagroups_apply(body: MetagroupApplyBody) -> dict[str, Any]:
        try:
            return ctx.metagroups.apply_action(**body.model_dump())
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except PermissionError as exc:
            raise HTTPException(403, str(exc))
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))

    # ---- Ad-hoc Sandbox: Near-Target Upscale Visual Inspector --------------
    @app.get("/api/sandbox/near-target-upscale", tags=["sandbox"])
    def sandbox_near_target_upscale(
        target: int = Query(default=768, ge=128, le=4096),
        tolerance_pct: float = Query(default=10.0, ge=1.0, le=50.0),
        limit: int = Query(default=40, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        import math

        min_px = int(math.ceil(target * (1.0 - tolerance_pct / 100.0)))
        total_row = ctx.db.one(
            """
            SELECT COUNT(*) AS n
            FROM assets
            WHERE status='active' AND media_type='image'
              AND width IS NOT NULL AND height IS NOT NULL
              AND MIN(width, height) >= ? AND MIN(width, height) < ?
            """,
            (min_px, target),
        ) or {"n": 0}
        rows = ctx.db.query(
            """
            SELECT a.id, a.path, a.width, a.height, a.size_bytes,
                   (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
                   (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author
            FROM assets a
            WHERE a.status='active' AND a.media_type='image'
              AND a.width IS NOT NULL AND a.height IS NOT NULL
              AND MIN(a.width, a.height) >= ? AND MIN(a.width, a.height) < ?
            ORDER BY MIN(a.width, a.height) DESC, a.id DESC
            LIMIT ? OFFSET ?
            """,
            (min_px, target, limit, offset),
        )
        items = []
        for r in rows:
            w, h = int(r["width"]), int(r["height"])
            scale = float(target) / float(min(w, h))
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            # Guarantee both sides >= target
            if min(new_w, new_h) < target:
                if w <= h:
                    new_w = target
                    new_h = int(round(h * (target / float(w))))
                else:
                    new_h = target
                    new_w = int(round(w * (target / float(h))))
            items.append({
                "id": int(r["id"]),
                "name": Path(str(r["path"])).name,
                "platform": r.get("platform") or "",
                "author": r.get("author") or "",
                "width": w,
                "height": h,
                "min_side": min(w, h),
                "pct_below_target": round(100.0 * (1.0 - min(w, h) / float(target)), 1),
                "target_width": new_w,
                "target_height": new_h,
                "scale_factor": round(scale, 4),
                "orig_url": f"/api/assets/{r['id']}/file",
                "thumb_url": f"/api/assets/{r['id']}/thumb",
            })
        return {
            "target": target,
            "tolerance_pct": tolerance_pct,
            "min_px": min_px,
            "total": int(total_row["n"]),
            "items": items,
            "engines": ctx.upscaler.list_engines(),
        }

    @app.post("/api/sandbox/near-target-upscale/preview", tags=["sandbox"])
    def sandbox_near_target_preview(body: SandboxUpscalePreviewBody) -> dict[str, Any]:
        row = ctx.db.one("SELECT id, path, width, height FROM assets WHERE id=?", (int(body.asset_id),))
        if not row:
            raise HTTPException(404, f"Asset {body.asset_id} not found")
        src = Path(str(row["path"]))
        if not src.is_file():
            raise HTTPException(400, f"Asset file missing on disk: {src}")
        w, h = int(row["width"] or 0), int(row["height"] or 0)
        if min(w, h) <= 0:
            raise HTTPException(400, "Invalid image dimensions")
        scale = float(body.target) / float(min(w, h))
        if w <= h:
            new_w = int(body.target)
            new_h = int(round(h * scale))
        else:
            new_h = int(body.target)
            new_w = int(round(w * scale))

        out_dir = ctx.ws.p("sandbox", "upscale_qa")
        rc = "external" if body.engine in ("fsr-1.0", "fsr-vulkan-placebo") else "cpu"
        try:
            _, res = ctx.concurrency.run_sync(
                kind="sandbox_upscale_preview",
                resource_class=rc,
                fn=lambda _tc: ctx.upscaler.upscale_image(
                    src,
                    engine=body.engine,
                    scale=None,
                    resize_x=new_w,
                    resize_y=new_h,
                    sharpness=body.sharpness,
                    color_boost=body.color_boost,
                    output_dir=out_dir,
                ),
                priority=PRIORITY_INTERACTIVE,
                source="ui",
                payload={"asset_id": int(body.asset_id), "engine": body.engine},
                timeout=130.0,
            )
            out_name = Path(res["output_path"]).name
            return {
                **res,
                "asset_id": int(body.asset_id),
                "orig_url": f"/api/assets/{body.asset_id}/file",
                "upscaled_url": f"/api/sandbox/file/{out_name}",
            }
        except BackpressureError as exc:
            raise HTTPException(429, str(exc))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc))
        except RuntimeError as exc:
            raise HTTPException(424, str(exc))

    @app.get("/api/sandbox/file/{filename}", tags=["sandbox"])
    def sandbox_file(filename: str):
        safe = Path(filename).name
        p = ctx.ws.p("sandbox", "upscale_qa", safe)
        if not p.is_file():
            raise HTTPException(404, "Sandbox preview file not found")
        return FileResponse(p)

    # ---- Frontend estático (SPA compilada em frontend/dist) ----------------
    dist_dir = ROOT / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="spa")

    return app


app = create_app()
