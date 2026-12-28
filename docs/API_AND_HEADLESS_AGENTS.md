# Headless Execution, REST/SSE API & Autonomous Agent Guide

> **Base URL (default):** `http://127.0.0.1:7870`  
> **Live Interactive Swagger UI:** `http://127.0.0.1:7870/docs`  
> **ReDoc Reference:** `http://127.0.0.1:7870/redoc`  
> **OpenAPI 3.1 JSON Schema:** `http://127.0.0.1:7870/openapi.json`  
> **Agent Capability Manifest:** `http://127.0.0.1:7870/api/agent/manifest`

`curator` is **100% headless-capable**. Every feature exposed in the React web interface is backed by stateless JSON HTTP endpoints, a real-time Server-Sent Events (`SSE`) stream, and a deterministic JSON CLI (`python -m curator ...`) suitable for automated test suites, CI pipelines, MCP servers, and future Agentic Graph workflows.

---

## 1. How Headless Mode Works Across Layers

| Layer | Headless Mechanism | Notes |
| :--- | :--- | :--- |
| **Core Backend** | FastAPI REST + SSE (`/api/*`) | Zero UI coupling; full state stored in SQLite WAL (`workspace/db/curator.db`) + filesystem manifests |
| **CLI Mode** | `python -m curator <subcommand>` | Runs `status`, `classify`, and `collect --wait` directly in terminal/scripts with structured JSON stdout and deterministic exit codes |
| **Social & Site Scrapers** | `gallery-dl` subprocesses | Pure Python HTTP extractors; runs completely headless without opening any X11/Wayland window |
| **Booru / JSON Adapters** | `httpx` native client | Pure headless JSON pagination with automatic archive deduplication |
| **Browser Automation (Optional)** | `selenium` + standalone `geckodriver` | Installed in `.venv` + `workspace/tools/bin/geckodriver`; supports `--headless` (`MOZ_HEADLESS=1`) for automated integration tests |

---

## 2. Agent Discovery & Safety Protocol (`/api/agent/manifest`)

Before orchestrating tasks, an autonomous agent or test runner should query:

```http
GET /api/agent/manifest
```

### Job State Machine for Agents & Automated Tests

```text
queued ──► running ──► completed   (exit 0: all items succeeded or partial non-fatal 404s)
              │
              ├──────► failed      (terminal error after retries exhausted)
              ├──────► cancelled   (aborted by user/agent)
              ├──────► paused      (explicitly paused)
              └──────► needs_action (HUMAN GATE: CAPTCHA/checkpoint or expired credentials)
```

### Mandatory Agent Rules
1. **Never Bypass Security Gates:** When a job or item transitions to `status: "needs_action"` (or an alert with `kind: "captcha_or_checkpoint"` / `"auth_required"` appears in `/api/alerts`), the agent **must immediately stop automated retries** and notify the human operator.
2. **Respect Platform Concurrency & Cooldowns:** `curator` enforces at most 1 active worker per platform and tracks `cooldown_remaining_s` in `GET /api/platforms`. Agents should inspect `GET /api/platforms` rather than spawning parallel processes.
3. **Isolated Test Workspaces:** Automated tests should always pass a temporary workspace (`create_app(tmp_path)` in Python, `--workspace /tmp/test_ws` in CLI, or `CURATOR_WORKSPACE=/tmp/test_ws` env var) and set `CURATOR_SKIP_TOOL_UPDATE=1` so tests run offline and deterministically.

---

# 3. Headless CLI Reference (`python -m curator` / `curator`)

Activate `.venv` (or invoke `./.venv/bin/curator` / `./.venv/bin/python -m curator` directly):

```bash
# 1. Inspect health, workspace paths, scraper versions, and GPU/CPU plan as JSON:
./.venv/bin/python -m curator status

# 2. Extract and segment URLs from raw text or a file (.txt/.csv/.json/.html):
./.venv/bin/python -m curator classify "https://x.com/artist https://huggingface.co/datasets/owner/repo"
./.venv/bin/python -m curator classify --file links.txt

# 3. Run a headless collection job and wait for completion (exit 0 = completed, 2 = failed/needs_action, 3 = timeout):
./.venv/bin/python -m curator collect \
  --url "https://www.pexels.com/search/cat/" \
  --max-items 10 \
  --delay "1.0-2.0" \
  --wait \
  --timeout 180

# 4. List or invoke any of the 15 vision models / VLM providers in JSON:
./.venv/bin/python -m curator model list
./.venv/bin/python -m curator model aesthetic-quality --path /path/to/image.png
./.venv/bin/python -m curator model redrocket-hydra-3.5 --asset-id 42

# 5. Automated self-test across all 15 vision models ('check' = fast CLI+weights, 'infer' = live inference):
./.venv/bin/python -m curator selftest --mode check
./.venv/bin/python -m curator selftest --mode infer

# 6. Start the official CuratorAI MCP Server (stdio or Streamable HTTP):
./mcp.sh
./.venv/bin/python -m curator mcp --transport http --host 127.0.0.1 --port 7871
```

### Standalone Model CLI Scripts (`scripts/models/*.py`)

Every vision model and VLM provider also has an independent executable script under `scripts/models/` supporting `--json`, `--device auto|cuda|cpu`, `--recursive`, and `--limit`:

| Model ID | Standalone Script | Output |
| :--- | :--- | :--- |
| `domain-classifier` | `scripts/models/prefly_classify.py` | Pre-Fly (`SigLIP-384 + DINOv2-Large`) art vs slop probabilities |
| `aesthetic-quality` | `scripts/models/aesthetic_scorer.py` | Aesthetic & quality score (`cafe_aesthetic`) |
| `redrocket-hydra-3.5` | `scripts/models/hydra_tagger.py` | 8,886-tag multi-head predictions + optional `.txt` sidecars |
| `jtp-3` | `scripts/models/jtp3_tagger.py` | `JTP_PILOT2` (`ViT-SO400M SigLIP-384` `GatedHead`) tags + scores |
| `wd-v3-onnx` | `scripts/models/wd_v3_tagger.py` | `WD-v3 EVA02-Large ONNX` tags & ratings |
| `yolo-v11-bbox` | `scripts/models/yolo_detect.py` | `YOLOv11m` COCO object/person bounding boxes |
| `yolo-character-face` | `scripts/models/yolo_face_detect.py` | Character/face bounding boxes |
| `yolo11x-watermark` | `scripts/models/watermark_inpaint.py --detect-only` | `YOLO11x` watermark, signature & Patreon banner boxes |
| `lama-inpainting` | `scripts/models/watermark_inpaint.py --output-dir ...` | Patch-based 512×512 `LaMa` ONNX watermark removal |
| `sam-hq` | `scripts/models/sam_hq_segment.py` | `SAM-HQ` (`ViT-H`) high-quality instance masks |
| `mediapipe-landmarks` | `scripts/models/mediapipe_landmarks.py` | MediaPipe Tasks face & pose landmarks |
| `siglip2-embeddings` | `scripts/models/siglip2_embed.py` | L2-normalized `768d` SigLIP2 semantic embeddings |
| `dinov2-embeddings` | `scripts/models/dinov2_embed.py` | L2-normalized `1024d` DINOv2-Large structural embeddings |
| `rapidocr` | `scripts/models/rapidocr_detect.py` | `RapidOCR` (`PP-OCRv6`) text polygons & transcriptions |
| `vlm-provider` | `scripts/models/vlm_infer.py` | Configured local/cloud OpenAI-compatible VLM inference |

---

## 3.5 CuratorAI MCP Server (`Model Context Protocol`)

Curator ships a built-in `FastMCP` server (`CuratorAI`) in `backend/curator/mcp_server.py` (launcher: `./mcp.sh`) so AI coding and curation agents (Claude Code, Cursor, Antigravity, Gemini CLI, Codex) can orchestrate scraping, deduplication, tagging, watermark QA, VLM arbitration, and subset splitting natively.

### MCP Client Configuration (`mcpServers`)

```json
{
  "mcpServers": {
    "curator-ai": {
      "command": "/path/to/curator/mcp.sh",
      "args": []
    }
  }
}
```

### Exposed MCP Resources & Tools
- **Resources (4):**
  - `curator://manifest` — Version, workspace paths, safety contract, and callable model IDs.
  - `curator://analytics/coverage` — Per-artist and per-subset curation coverage metrics.
  - `curator://models/catalog` — Full readiness catalog of local models and external VLM providers.
  - `curator://review/queue` — Pending human/agent review queue items (abstentions & Smart Crop approvals).
- **Tools (22):**
  - `curator_system_status`, `curator_coverage_analytics`
  - `curator_classify_urls`, `curator_create_collect_job`, `curator_job_control`
  - `curator_search_assets`, `curator_inspect_asset`, `curator_manage_aliases`, `curator_split_subsets`, `curator_dedup_3level`
  - `curator_list_vision_models`, `curator_run_vision_model`, `curator_vlm_analyze`, `curator_watermark_preview`, `curator_pipeline`, `curator_selftest`
  - `curator_multimodal_classify`, `curator_review_queue`, `curator_smart_crop_propose`, `curator_smart_crop_decide`, `curator_asset_lineage`, `curator_eval_ground_truth`

---

## 4. Complete HTTP API Reference

### 4.1 System, Environment & Hardware

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Liveness check, version, workspace/library/DB paths, active asset & job counts |
| `GET` | `/api/agent/manifest` | Machine-readable capability list, state machine, and safety contract |
| `GET` | `/api/dashboard` | Consolidated overview: asset/job counts, real disk free/total bytes, GPU summary, runtime stacks, recent jobs/media |
| `GET` | `/api/environment` | Detailed verification of all 7 dependency groups (`core`, `scrapers`, `torch`, `models`, `hydra_runtime`, `vision_annotation`, `onnxruntime`) |
| `GET` | `/api/hardware` | Detected GPUs (`nvidia-smi` VRAM + PCIe Gen/Width), PyTorch CUDA, ONNX providers, execution fallback chain |
| `POST` | `/api/hardware/benchmark` | Runs live `FP32` / `FP16` / `BF16` TFLOPS benchmark and caches optimal precision |
| `GET` | `/api/workspace` | Lists all isolated workspace subdirectories (`sandbox`, `captures`, `secrets`, `archives`, `annotations`, `state`, `subsets`) |
| `GET` | `/api/settings` | Returns `workspace/config/settings.yaml` |
| `PATCH` | `/api/settings` | Deep-merges configuration updates (e.g. `{"paths": {"library": "/mnt/Linux/lib"}}`) |
| `GET` | `/api/tools` | Installed versions and update status of `gallery-dl` and `yt-dlp` |
| `POST` | `/api/tools/update?channel=stable\|nightly` | Triggers immediate scraper upgrade (`stable` PyPI or `nightly` Codeberg git) |

---

### 4.2 URL Classification & Source Discovery

#### `POST /api/classify`
Extracts, normalizes, and segments URLs into `(platform, kind, identifier, engine, auth_hint)`.

**Request:**
```json
{
  "text": "https://fxtwitter.com/some_artist\nhttps://www.pexels.com/pt-br/procurar/cyberpunk/\nbooru://e621/wolf+solo"
}
```

**Response:**
```json
{
  "total": 3,
  "by_platform": {"x": 1, "pexels": 1, "e621": 1},
  "by_kind": {"profile": 1, "search": 1, "tag_search": 1},
  "items": [
    {
      "raw": "https://fxtwitter.com/some_artist",
      "normalized_url": "https://x.com/some_artist",
      "platform": "x",
      "kind": "profile",
      "identifier": "@some_artist",
      "engine": "gallery-dl",
      "auth_hint": "required",
      "notes": "Perfil @some_artist (timeline)"
    }
  ]
}
```

- `POST /api/classify/upload` — Multipart `file` upload (`.txt`, `.csv`, `.json`, `.html`).
- `GET /api/booru/sources` — Lists all 9 native Booru/JSON adapters (`e621`, `e926`, `danbooru`, `gelbooru`, `safebooru`, `rule34`, `konachan`, `yandere`, `generic-json`).
- `GET /api/extractors?q=<query>` — Introspects all 270+ `gallery-dl` extractor categories, subcategories, and example URLs.

---

### 4.3 Per-Platform Rate Limits, Presets & Anti-Block State

#### `GET /api/platforms`
Returns rate-limit settings, `paused` flag, `cooldown_remaining_s`, and `busy` status per site.

#### `PATCH /api/platforms/{platform}`
Saves per-site default request jitter, item limit, or pauses/resumes a platform.

```json
{
  "sleep_request": [0.5, 1.5],
  "sleep_item": [0.5, 1.5],
  "default_max_items": 200,
  "paused": false
}
```

---

### 4.4 Credentials & Session Cookies

- `GET /api/credentials?platform=x` — Lists registered profiles (never exposes raw secret values).
- `POST /api/credentials` — Registers and validates a profile:
  ```json
  {
    "platform": "x",
    "name": "scraper-secondary",
    "cred_type": "cookies_file",
    "priority": 10,
    "cookies_text": "# Netscape HTTP Cookie File..."
  }
  ```
  *(Supports `"cookies_file"` in Netscape or Cookie-Editor JSON, `"cookies_browser"`, or `"api_key"`).*
- `POST /api/credentials/{cred_id}/validate` — Re-validates required cookies and expiration dates.
- `PATCH /api/credentials/{cred_id}?enabled=true|false` — Enables or disables a profile.
- `DELETE /api/credentials/{cred_id}` — Deletes record and removes cookie file from `workspace/secrets/cookies/`.

---

### 4.5 Collection Jobs, Logs & Raw Captures

#### `POST /api/jobs/collect`
Creates and enqueues a persistent collection job.

```json
{
  "name": "Pexels Portrait Reference Batch",
  "urls": ["https://www.pexels.com/search/portrait/"],
  "options": {
    "max_items": 25,
    "use_archive": true,
    "x_media_only": true,
    "sleep_request": [1.0, 2.0]
  }
}
```
*(Pass `"sleep_request": [0, 0]` for zero-delay local/whitelisted endpoints, or omit `"sleep_request"` to use each platform's saved preset).*

- `GET /api/jobs?limit=100` — Lists jobs ordered by creation date.
- `GET /api/jobs/{job_id}` — Full job status, per-item breakdown (`items`), and structured `logs`.
- `GET /api/jobs/{job_id}/items/{item_id}/capture` — Plain-text raw `stdout/stderr` capture from `workspace/captures/<job_id>/item_<item_id>.log`.
- `POST /api/jobs/{job_id}/pause` — Terminates active subprocesses cleanly and pauses remaining items.
- `POST /api/jobs/{job_id}/resume` — Re-queues `needs_action` / `failed` items and resumes execution.
- `POST /api/jobs/{job_id}/cancel` — Cancels the job permanently.

---

### 4.6 Assets, Multi-Origin Metadata, Subsets & Live SSE

- `GET /api/assets?platform=pexels&author=...&q=...&media_type=image&limit=60&offset=0` — Paginated unique assets (`SHA-256` deduplicated) + `top_authors`.
- `GET /api/assets/{asset_id}` — Asset metadata + all linked `origins` (`post_id`, `post_url`, `source_url`, `text`, `tags`, `job_id`).
- `GET /api/assets/{asset_id}/thumb` — Cached `320px` WebP thumbnail.
- `GET /api/assets/{asset_id}/file` — Original immutable media file.
- `GET /api/subsets` / `POST /api/subsets` — Reads or writes exportable subset manifests (`workspace/subsets/<slug>/manifest.json`).
- `GET /api/alerts` / `POST /api/alerts/{alert_id}/resolve` — Lists or resolves operational alerts.
- `GET /api/events` — Real-time `text/event-stream` emitting JSON envelopes `{"event": "<type>", "data": ...}` for `job`, `job_log`, `alert`, `platforms`, `assets_ingested`, and `tools`.

---

### 4.7 Agent-Callable Vision Models, VLM Inference, Watermark QA, Aliases, Dedup & Pipelines

- `GET /api/models/callable` — Lists all 15 callable vision models & VLM runner entries with `script_exists`, `weights_ready`, and `ready`.
- `POST /api/models/selftest` — Runs automated model verification (`{"mode": "check" | "infer", "model_ids": [...], "device": "auto"}`).
- `POST /api/models/{model_id}/invoke` — Invokes any callable vision model on `{"asset_id": 123}` or `{"path": "/abs/or/rel/path.png", "device": "auto"}` and returns structured JSON predictions + `latency_ms`.
- `POST /api/providers/{provider_id}/infer` — VLM Provider Router: runs vision/text prompt inference on a configured VLM provider (`provider_id="auto"` prefers local/LAN providers like LM Studio before cloud providers like BeaverAI; users should select/order their preferred fallback models via `GET /api/providers` and `model_override` according to availability).
- `GET /api/aliases`, `POST /api/aliases`, `GET /api/aliases/suggestions` — Virtual artist alias tree management across platforms and split subfolders.
- `POST /api/subsets/random-split` — Balanced N-way random dataset partition preserving single-artist provenance.
- `POST /api/watermark/preview` / `GET /api/watermark/list` — Non-destructive `YOLO11x + LaMa (512x512 patch)` watermark detection and removal QA previews.
- `POST /api/dedup/3level` — 3-level deduplication (`pHash` → `FAISS` → `SSIM`) distinguishing true duplicates from visually similar distinct artworks.
- `GET /api/analytics/coverage` — Dataset curation coverage metrics per artist and subset.
- `GET /api/pipeline/presets`, `POST /api/pipeline/run`, `GET /api/pipeline/runs/{run_id}`, `POST /api/pipeline/runs/{run_id}/retry` — Configurable multi-stage curation pipelines with human-review gates.
- `POST /api/vision/classify` — Conditional multimodal DAG classifier (5 independent axes: Container, Content, Technique, Spatial Elements, Selective Relevance + calibrated abstention triggers).
- `GET /api/vision/pool/status` / `POST /api/vision/pool/unload` — VRAM-resident vision pool status and manual release.
- `POST /api/eval/splits/build`, `GET /api/eval/ground-truth`, `POST /api/eval/ground-truth/label` — Zero-leakage cluster-stratified Calibration / Blind Hold-out splits and human Ground Truth labeling.
- `POST /api/smart-crop/propose` / `POST /api/smart-crop/decide` — Non-destructive Smart Crop staging and Copy-on-Write approval (`workspace/library/derived/smart_crop/`).
- `GET /api/assets/{asset_id}/versions` / `POST /api/assets/{asset_id}/rollback` — Immutable `asset_versions` lineage audit and 1-click rollback.
- `GET /api/review-queue` / `POST /api/review-queue/resolve` — Persistent queue for abstained items and Smart Crop approvals.
- `GET /api/upscale/engines` / `POST /api/upscale` — Non-destructive image upscaling (`fsr-1.0`: AMD FidelityFX CAS via Wine).
- `GET /api/watermark/directories`, `POST /api/watermark/preview`, `POST /api/watermark/apply`, `GET /api/watermark/apply/status` — Directory-level watermark detection and LaMa batch removal with automatic QA samples.
- `POST /api/retention/purge` / `POST /api/retention/purge-expired` — Selective tombstone purge retaining `SHA-256` + `pHash` fingerprints in `seen_assets`.
- `GET /api/metagroups/presets`, `POST/DELETE /api/metagroups/rules`, `POST /api/metagroups/query`, `POST /api/metagroups/apply` — Reusable metagroup rules with PT/EN regex parsing, `AND`/`OR` rule combination, `dry_run` preview, and batch execution.

---

## 5. Automated Testing & Agent Integration Examples

### Example A — In-Process Automated Test (`pytest` + `FastAPI TestClient`)
```python
import os
from pathlib import Path
from fastapi.testclient import TestClient
from curator.app import create_app

def test_agent_workflow(tmp_path: Path):
    os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        manifest = client.get("/api/agent/manifest").json()
        assert manifest["headless"] is True

        cls = client.post("/api/classify", json={"text": "https://www.pexels.com/search/forest/"}).json()
        assert cls["items"][0]["platform"] == "pexels"
```

### Example B — External Agent Polling Loop (`httpx`)
```python
import time
import httpx

BASE = "http://127.0.0.1:7870"

with httpx.Client(base_url=BASE, timeout=30.0) as client:
    job = client.post("/api/jobs/collect", json={
        "name": "Agent Batch",
        "urls": ["https://www.pexels.com/search/architecture/"],
        "options": {"max_items": 10, "sleep_request": [1.0, 2.0]},
    }).json()["job"]

    while job["status"] in ("queued", "running"):
        time.sleep(1.5)
        job = client.get(f"/api/jobs/{job['id']}").json()["job"]

    if job["status"] == "needs_action":
        alerts = client.get("/api/alerts").json()["alerts"]
        raise RuntimeError(f"Human intervention required: {alerts}")

    print(f"Finished with status={job['status']}, downloaded={job['downloaded']}")
```
