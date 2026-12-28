# CuratorAI — Multimodal Dataset Curation, Vision Analysis & MCP Server

**Topics:** `MCP` · `AI` · `Dataset-Curation` · `Computer-Vision` · `Python`  
**License:** [MIT License](LICENSE)

---

## About

**CuratorAI** is a local-first **Model Context Protocol (MCP)** server, headless REST/SSE API, and CLI platform built for autonomous AI agents and human curators to collect, analyze, deduplicate, clean, and export visual datasets.

Instead of forcing complex or hybrid images into rigid single-label buckets, CuratorAI combines local vision models (`SigLIP2`, `DINOv2`, `Hydra 3.5`, `YOLO`, `SAM-HQ`, `RapidOCR`, `LaMa`, `FSR`) with configurable **OpenAI-compatible VLM routers**, **5-axis multimodal classification**, **formal uncertainty abstention**, **non-destructive Smart Crop**, and **reusable metagroup rules**.

---

## 1. Quick Integration for AI Agents (MCP `CuratorAI`)

`CuratorAI` exposes a built-in `FastMCP` server ([mcp_server.py](backend/curator/mcp_server.py)) over `stdio` or `Streamable HTTP`, backed by a unified Python service layer with **25 MCP tools**, **4 MCP resources**, **16 callable local/remote vision models**, and **111 REST endpoints**.

### MCP Client Config (`mcpServers`)

**Linux / macOS:**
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

**Windows:**
```json
{
  "mcpServers": {
    "curator-ai": {
      "command": "C:\\path\\to\\curator\\mcp.bat",
      "args": []
    }
  }
}
```

Or launch via Streamable HTTP / SSE (Linux or Windows):

```bash
python -m curator mcp --transport http --host 127.0.0.1 --port 7871
```

### Discovery & Safety Contract
- **Agent Manifest:** `GET /api/agent/manifest` (or MCP resource `curator://manifest`)
- **OpenAPI 3.1 / Swagger:** `GET /openapi.json` · `GET /docs`
- **Live SSE Events:** `GET /api/events`
- **Mandatory Safety Rules:**
  1. `never_bypass_captcha = true` — if a collection job enters `needs_action` or `paused`, stop retries and escalate to the human operator.
  2. Non-destructive by default — Smart Crop (`Copy-on-Write` to `library/derived/smart_crop/`) and Watermark Removal (`library/derived/watermark_cleaned/`) preserve original files in `library/raw/`.
  3. Formal abstention — uncertain or hybrid items are routed to `review_queue` (`status = "uncertain"`) rather than forced into a single class.

---

## 2. MCP Resources & Tools Reference (`25 Tools · 4 Resources`)

### MCP Resources (4)
| URI | Description |
| :--- | :--- |
| `curator://manifest` | Server version, workspace/library paths, safety rules, and all 16 callable model IDs |
| `curator://analytics/coverage` | Per-artist (alias-aware) and per-subset curation coverage (`% watermarked`, `% slop`, `% tagged`, `needs_review`) |
| `curator://models/catalog` | Local model readiness (`script_exists`, `weights_ready`), runtime environments, and VLM providers |
| `curator://review/queue` | Pending human/agent review items (abstentions, specialist conflicts, Smart Crop approvals) |

### MCP Tools (25)
| Category | Tool Name | Purpose |
| :--- | :--- | :--- |
| **System & Analytics** | `curator_system_status` | Health, active/quarantined asset counts, GPU/VRAM hardware, and model readiness (`16/16`) |
| | `curator_coverage_analytics` | Dataset curation coverage breakdown by canonical artist and subset |
| **Collection & Jobs** | `curator_classify_urls` | Extract, normalize, and segment URLs (social platforms, Boorus, Hugging Face Datasets, etc.) |
| | `curator_create_collect_job` | Enqueue polite anti-blocking collection jobs (supports `--wait` and Hugging Face datasets) |
| | `curator_job_control` | Inspect, pause, resume, or cancel collection jobs (`get \| pause \| resume \| cancel`) |
| **Library, Lineage & Retention** | `curator_search_assets` | Search active assets with virtual artist alias expansion (`AliasManager`) |
| | `curator_inspect_asset` | Full asset record, multi-origin metadata, `.txt` caption tags, classifications, and stage states |
| | `curator_manage_aliases` | List, auto-suggest, or bind multi-platform/multi-handle artist alias trees |
| | `curator_split_subsets` | Balanced random N-way partition (`subset_01..N`) preserving single-artist provenance |
| | `curator_dedup_3level` | 3-level deduplication (`pHash` → `FAISS` → `SSIM` + `SIFT/RANSAC` sub-crop verification) |
| | `curator_asset_lineage` | Inspect immutable `asset_versions` history or perform 1-click rollback (`get \| rollback`) |
| | `curator_retention_purge` | Selective tombstone purge for discarded memes/slop (retains `SHA-256` + `pHash` to block re-ingestion) |
| | `curator_metagroup` | Discover, save/delete custom rules, combine (`AND`/`OR`), preview (`dry_run`), and apply batch actions (`presets \| query \| apply \| save_rule \| delete_rule`) |
| **Vision Models & VLM** | `curator_list_vision_models` | List all 16 callable vision models and configured VLM providers |
| | `curator_run_vision_model` | Invoke any of the 16 vision models on an `asset_id` or `path` |
| | `curator_vlm_analyze` | Multimodal prompt inference via configured local or cloud OpenAI-compatible VLM providers |
| | `curator_selftest` | Run automated readiness (`check`) or live inference (`infer`) across vision models |
| **5-Axis DAG, Crop, Watermark & Upscale** | `curator_multimodal_classify` | Run conditional 5-axis DAG classifier (Container, Content, Technique, Spatial Elements, Relevance) with formal abstention |
| | `curator_review_queue` | List or resolve pending abstention / conflict items (`list \| resolve`) |
| | `curator_smart_crop_propose` | Propose non-destructive Smart Crop with configurable `target_resolution` (`768` default) and `upscale_mode` |
| | `curator_smart_crop_decide` | Approve (`Copy-on-Write`), keep original, or reject a Smart Crop proposal |
| | `curator_watermark_preview` | Detect watermarks/signatures (`YOLO11x`) and generate patch-based `LaMa` previews |
| | `curator_upscale_image` | Non-destructive upscaling (`fsr-cas-cpu`, `fsr-1.0`, `lanczos`, `bicubic`) |
| | `curator_pipeline` | Manage configurable multi-stage pipelines (`presets \| runs \| start \| status \| retry`) |
| | `curator_eval_ground_truth` | Build zero-leakage cluster-stratified Calibration / Blind Hold-out splits (`build_splits \| list`) |

---

## 3. MCP Operational Contracts (Execution Mode, Idempotency & Recovery)

Every CuratorAI MCP tool and async REST endpoint follows a predictable operational contract:

| Tool / Operation | Mode | Duplicate Execution Risk | Progress Tracking | Interruption / Stop | Failure Recovery | Runtime Mutability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `curator_create_collect_job` | **Sync** if `wait=True`, **Async** if `wait=False` | Calling twice creates 2 distinct `job_id`s (media itself is deduplicated by `seen_assets` + `booru_archive`) | `curator_job_control(job_id, "get")` or SSE `/api/events` | `curator_job_control(job_id, "pause" \| "cancel")` | `curator_job_control(job_id, "resume")` re-queues `failed`/`needs_action` items | Job `options` are immutable; platform rate limits (`PATCH /api/platforms/{p}`) apply on next item/resume |
| `curator_pipeline` | **Async** (`action="start" \| "retry"`); **Sync** (`presets \| runs \| status`) | `action="start"` creates a new `run_id` every call — check `action="runs"` first | `curator_pipeline(action="status", run_id=...)` | Poll `status` until completion | `curator_pipeline(action="retry", run_id=...)` skips `done` stages (`params_hash`) and retries only `failed`/`pending` | Run `config_json` is frozen at start; `settings.yaml` changes affect new runs |
| `POST /api/watermark/apply` | **Async** (background batch) | Calling while `status="running"` returns the active state instead of spawning a duplicate batch | `GET /api/watermark/apply/status` | Poll until `status` is `completed` or `error` | Re-run safely (`derived_folder` overwrites cleanly; `in_place_with_backup` preserves initial backup) | `conf`, `pad`, and `output_mode` are frozen for the active batch |
| `curator_multimodal_classify` | **Sync** (per asset/path) | Idempotent for `(asset_id, asset_sha256)`; archives prior decision (`is_current=0`) if re-run | Immediate JSON return | Standard call timeout | Safe to re-invoke anytime | Profile thresholds (`target_resolution`, `upscale_mode`, `tau_low`, `tau_high`) can be overridden per call |
| `curator_smart_crop_decide` / `curator_asset_lineage` | **Sync** (transactional) | Idempotent by derived `version_sha256` in `asset_versions` | Immediate JSON return | Single transaction | `curator_asset_lineage(asset_id, action="rollback")` restores original `sha256` in 1 call | `target_resolution` & `upscale_mode` can be chosen at approval time |
| `curator_retention_purge` | **Sync** (permission-gated) | Idempotent (`purged_tombstone` preserves `sha256` + `pHash` in `seen_assets`) | Immediate JSON return | Blocked (`403`) unless `allow_delete=True` or policy permits | Irreversible on disk once deleted (audit kept in `retention_audit_log`) | `discard_phash_max_dist` is configurable in `curation.retention` |
| `curator_run_vision_model` / `curator_vlm_analyze` / `curator_upscale_image` | **Sync** (per call) | Safe to retry (non-destructive outputs in `sandbox/` or JSON stdout) | Immediate JSON + `latency_ms` | Standard call timeout (`180s` models, `90s` VLM) | Re-invoke or switch `provider_id` / `model_override` | `device`, `model_override`, `scale`, `sharpness` are per-call |

---

## 4. Callable Vision Models & Standalone CLI Scripts (`16 Verified`)

Every model is callable uniformly through:
- **REST:** `POST /api/models/{model_id}/invoke` (`{"asset_id": 123}` or `{"path": "..."}`)
- **CLI:** `python -m curator model <model_id> --path ...`
- **Standalone Script:** `python scripts/models/<script>.py <path> --json`
- **MCP:** `curator_run_vision_model`

| Model ID | Standalone Script | Runtime / Weights | Output Type |
| :--- | :--- | :--- | :--- |
| `domain-classifier` | `scripts/models/prefly_classify.py` | PyTorch (`SigLIP-384 + DINOv2-Large` Pre-Fly heads) | Ranked categories + active multilabel set |
| `aesthetic-quality` | `scripts/models/aesthetic_scorer.py` | PyTorch (`cafeai/cafe_aesthetic`) | Aesthetic probability `[0, 1]` |
| `redrocket-hydra-3.5` | `scripts/models/hydra_tagger.py` | PyTorch + `pyvips` (`hydra-3.5.safetensors`) | 8,886-tag multi-head predictions + `.txt` |
| `jtp-3` | `scripts/models/jtp3_tagger.py` | PyTorch (`JTP_PILOT2` ViT-SO400M `GatedHead`) | 9,083 illustration/furry tags + scores |
| `wd-v3-onnx` | `scripts/models/wd_v3_tagger.py` | ONNX GPU/CPU (`SmilingWolf/wd-eva02-large-v3`) | 10,861 anime/general tags + ratings |
| `yolo-v11-bbox` | `scripts/models/yolo_detect.py` | Ultralytics (`yolo11m.pt`) | COCO object/person bounding boxes |
| `yolo-character-face` | `scripts/models/yolo_face_detect.py` | Ultralytics (`character-face.pt`) | Character/face bounding boxes |
| `yolo11x-watermark` | `scripts/models/watermark_inpaint.py --detect-only` | Ultralytics (`yolo11x_watermark.pt`) | Watermark, signature & banner boxes |
| `lama-inpainting` | `scripts/models/watermark_inpaint.py` | ONNX (`inpainting_lama_2025jan.onnx`) | Patch-based 512×512 watermark removal |
| `fsr-upscale` | `scripts/models/fsr_upscale.py` | `fsr-cas-cpu` or `FidelityFX_CLI.exe` (+ Wine on Linux) | Upscaled image (`2x/3x/4x` or custom `WxH`) |
| `sam-hq` | `scripts/models/sam_hq_segment.py` | PyTorch (`sam_hq_vit_h.pth`) | High-quality instance mask from box/point |
| `mediapipe-landmarks` | `scripts/models/mediapipe_landmarks.py` | MediaPipe Tasks (`.task` landmarker models) | Face & pose landmarks |
| `siglip2-embeddings` | `scripts/models/siglip2_embed.py` | Transformers (`siglip2-base-patch16-384`) | L2-normalized `768d` semantic embeddings |
| `dinov2-embeddings` | `scripts/models/dinov2_embed.py` | `timm` (`vit_large_patch14_dinov2.lvd142m`) | L2-normalized `1024d` structural embeddings |
| `rapidocr` | `scripts/models/rapidocr_detect.py` | ONNX (`PP-OCRv6_det_small` + `rec_small`) | Text polygons + transcriptions |
| `vlm-provider` | `scripts/models/vlm_infer.py` | OpenAI-compatible HTTP (Local / LAN / Cloud VLM) | Structured multimodal vision reasoning |

---

## 5. VLM Provider Router (Local & Cloud OpenAI-Compatible Fallback)

Curator supports configuring multiple local, LAN, and cloud OpenAI-compatible vision providers with live model discovery, health checks, and **user-selectable fallback routing**:

- **Provider CRUD & Discovery:**
  - `GET /api/providers` — List configured providers (API keys masked).
  - `POST /api/providers` — Register `local_openai` (e.g. LM Studio `http://127.0.0.1:1234/v1`, Ollama `http://127.0.0.1:11434/v1`, vLLM), `remote_openai`, `openai_cloud`, `openrouter`, `gemini`, or `anthropic`.
  - `POST /api/providers/{provider_id}/test` — Live connectivity + vision-capable model discovery check.
- **User-Selected Fallback Strategy:**
  - Passing `provider_id="auto"` to `POST /api/providers/{provider_id}/infer` or `curator_vlm_analyze` routes across enabled providers, **preferring local/LAN servers first** (`location in ("local", "lan")`) before falling back to cloud providers (`location == "cloud"`).
  - Because availability, queue depth, and rate limits vary across local VRAM and cloud endpoints, users should **select and order their preferred fallback models** from the discovered list (`GET /api/providers` / `POST /api/providers/{id}/test`) and pass `provider_id` + `model_override` explicitly when needed.
  - Automatically passes `"reasoning_effort": "none"` and falls back to `reasoning_content` if `content` is empty.
  - **Example (`curl`):**
    ```bash
    curl -X POST http://127.0.0.1:7870/api/providers/auto/infer \
      -H "Content-Type: application/json" \
      -d '{"prompt": "Classify visual content and suitability as JSON.", "asset_id": 42, "max_tokens": 500}'
    ```

---

## 6. Core Modules & Endpoints

### A. Watermark Editor, Directory Batch Cleaning & Visual QA
- `GET /api/watermark/directories` — List image directories under `workspace/library/raw/` with per-folder image counts.
- `POST /api/watermark/preview` — Detect watermarks/signatures (`YOLO11x`) and stage non-destructive `LaMa` before/after QA samples.
- `POST /api/watermark/apply` — Run batch watermark removal over selected `directories` (`derived_folder` → `workspace/library/derived/watermark_cleaned/` or `in_place_with_backup` → `workspace/sandbox/watermark_backups/`), automatically staging `sample_count` before/after samples.
- `GET /api/watermark/apply/status`, `GET /api/watermark/list`, `GET /api/watermark/file/{filename}`.

### B. Image Upscaler (`fsr-cas-cpu`, `fsr-1.0`, `lanczos`, `bicubic`)
- `GET /api/upscale/engines` — List available upscaling engines and runtime readiness.
- `POST /api/upscale` — Non-destructive upscaling by `asset_id` or `path` (`scale: 2|3|4` or `resize_x`/`resize_y`, `sharpness`, `color_boost`).
- `POST /api/models/fsr/install` — Download and verify `FidelityFX_CLI.exe` (`v1.0.3`) directly from **Models & Environments**.
- **CLI:** `python -m curator upscale --path /path/to/img.png --engine fsr-cas-cpu --scale 2` · **MCP:** `curator_upscale_image`

### C. Multimodal 5-Axis Classification, Smart Crop, Lineage & Review Queue
- `POST /api/vision/classify` — Conditional multimodal DAG classifier across **5 independent axes**:
  1. **Container (`container_type`):** `direct_canvas | ui_screenshot | physical_capture | composite_layout`
  2. **Multilabel Content (`content_types`):** `illustration`, `photography`, `3d_render`, `comic_panel`, `chart_infographic`, `document_page`, `meme`, `ui_only`, `other`
  3. **Technique (`technique`):** `digital_2d`, `line_art_sketch`, `cel_shading`, `traditional_scan`, `cgi_3d`, `photorealistic`, `pixel_art`, `collage_photomontage`
  4. **Spatial Elements (`elements`):** `text_area_ratio`, `ui_chrome_ratio`, `watermark_area_ratio`, `irl_object_area_ratio`, bboxes, `smart_crop_candidate`
  5. **Selective Relevance (`relevance`):** `relevant | recoverable_by_crop | potentially_relevant | not_relevant | uncertain` (4 formal abstention triggers)
- `POST /api/smart-crop/propose` & `POST /api/smart-crop/decide` — Preserves original crop resolution by default (`target_resolution: 768` reference, optional `upscale_mode: "none" | "lanczos" | "bicubic" | "lanczos_if_below_target"`), with `Copy-on-Write` promotion to `library/derived/smart_crop/`.
- `GET /api/assets/{asset_id}/versions` & `POST /api/assets/{asset_id}/rollback` — Immutable `asset_versions` lineage and 1-click rollback.
- `GET /api/review-queue` & `POST /api/review-queue/resolve`.

### D. Collection, Scraping, Hugging Face Datasets, Aliases & Subsets
- `POST /api/classify` & `POST /api/classify/upload` — Extract and segment URLs across 300+ `gallery-dl` extractors, 9 native Booru JSON APIs (`GET /api/booru/sources`), Playwright Firefox, and Hugging Face Datasets (`huggingface.co/datasets/<owner>/<repo>`).
- `POST /api/jobs/collect`, `GET /api/jobs/{job_id}`, `POST /api/jobs/{job_id}/pause|resume|cancel`.
- `GET/POST/DELETE /api/credentials` & `POST /api/credentials/{cred_id}/validate` (supports cookies and HF read tokens).
- `GET/POST /api/aliases`, `GET /api/aliases/suggestions`, `POST /api/subsets`, `POST /api/subsets/random-split`.

### E. Deduplication, Selective Retention, Pre-Fly & Pipelines
- `POST /api/dedup/3level` — `pHash` → `FAISS` → `SSIM` + `SIFT/RANSAC` sub-image verification.
- `POST /api/retention/purge` & `POST /api/retention/purge-expired` — Selective tombstone purge retaining `SHA-256` + `pHash` in `seen_assets` to block re-ingestion of discarded memes/slop (`403` unless `allow_delete=True` / policy enabled).
- `GET/POST /api/prefly/*`, `POST /api/eval/splits/build`, `GET/POST /api/eval/ground-truth*`, `GET/POST /api/pipeline/*`, `GET /api/analytics/coverage`.

### F. Agent Metagroups & Regex Rule Engine (`Built-In & Custom Rules, Combination & Batch Actions`)
- `GET /api/metagroups/presets` — List built-in presets (`high_res_active`, `low_res_below_512`, `x_memes`, `uncertain_needs_review`, `recoverable_smart_crops`, `untagged_active`, `quarantined_memes`), user-saved custom rules, and supported batch actions.
- `POST /api/metagroups/rules` & `DELETE /api/metagroups/rules/{rule_id}` — Persist or remove reusable custom metagroup rules.
- `POST /api/metagroups/query` — Select matching assets via `preset_id`, `preset_ids` + `combine_mode` (`"AND" | "OR"`), `rule_text` (PT/EN regex), or structured `filters` (`platform`, `author`, `source_url_like`, `tags_query`, `tags_regex`, `filename_regex`, `visual_category`, `dataset_relevance`, `decision`, `res_mode`, `res_threshold`, `stage_id`, `stage_status`, `has_txt`, `subset_name`).
- `POST /api/metagroups/apply` — Preview (`dry_run: true`) or execute batch actions (`send_to_review`, `create_subset`, `classify_multimodal`, `watermark_preview`, `upscale`, `retention_purge`).
- **CLI:** `python -m curator metagroup query --presets x_memes,high_res_active --combine AND` · **MCP:** `curator_metagroup`

---

## 7. Cross-Platform Installation & System Requirements

### Prerequisites
- **Required on all OSes:** `Python 3.11+` (recommended via [`uv`](https://docs.astral.sh/uv/) or `Miniforge/Conda`), `Git`, and `Node.js 20+` (for building the React Web UI).
- **GPU Acceleration (Recommended):** NVIDIA GPU with CUDA drivers (`PyTorch CUDA` + `onnxruntime-gpu`). CPU fallback is also supported.
- **Optional OS-Specific Dependencies:**
  - **Linux:** `libvips` (`dnf install vips` / `apt install libvips42`) for `pyvips` / RedRocket Hydra 3.5; `wine` (with D3D11/OpenGL/Vulkan) only if running `fsr-1.0` (`FidelityFX_CLI.exe`), whereas `fsr-cas-cpu` runs natively without Wine.
  - **Windows:** `FidelityFX_CLI.exe` runs natively without Wine; if using `pyvips` / Hydra 3.5, place `libvips` Windows binaries in `PATH` or install `pyvips-binary`.

### Setup & Launch

#### Linux / macOS
```bash
git clone <repo-url> curator && cd curator
./install.sh          # Creates .venv / conda env, installs ML & scraper deps, builds UI
./run.sh              # Starts Web UI + REST API on http://0.0.0.0:7870
./mcp.sh              # Starts CuratorAI MCP Server (stdio)
```

#### Windows (PowerShell / CMD)
```powershell
git clone <repo-url> curator
cd curator
.\install.bat         # Or: powershell -ExecutionPolicy Bypass -File .\install.ps1
.\run.bat             # Starts Web UI + REST API on http://0.0.0.0:7870
.\mcp.bat             # Starts CuratorAI MCP Server (stdio)
```

### Verification Commands (After Installation)
```bash
python -m curator selftest --mode check   # Verify all 16 vision models & scripts readiness
python -m curator selftest --mode infer   # Verify live inference on synthetic test image
pytest tests -q                           # Run automated test suite
```

---

## 8. Web Interface Screenshots

| Dashboard | Collect (Social / Booru / Hugging Face) |
| :---: | :---: |
| ![Dashboard](docs/screenshots/01_dashboard.png) | ![Collect](docs/screenshots/02_collect.png) |

| Jobs & Queue | Library, Aliases & Subsets |
| :---: | :---: |
| ![Jobs](docs/screenshots/03_jobs.png) | ![Library](docs/screenshots/04_library.png) |

| Watermark Removal & Visual QA | Configurable Pipeline |
| :---: | :---: |
| ![Watermark QA](docs/screenshots/05_watermark_qa.png) | ![Pipeline](docs/screenshots/06_pipeline.png) |

| Sandbox (On-Demand Upscale Preview) | Models & Environments |
| :---: | :---: |
| ![Sandbox](docs/screenshots/07_sandbox_upscale.png) | ![Models & Environments](docs/screenshots/08_models_environments.png) |

| External VLM Providers (OpenAI-Compatible) |
| :---: |
| ![External Providers](docs/screenshots/09_external_providers.png) |

> **Publishing Note:** Replace local dataset screenshots with SFW demo assets and masked paths/IPs before pushing to a public repository.

---

## 9. License

Released under the [MIT License](LICENSE).
