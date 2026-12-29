# curator — Local-First Dataset Scraping, Segmentation & Curation Platform

> **Languages:** English (Default) · [Português (BR)](docs/README.pt-BR.md)  
> **Documentation:** [Collection, Cookies & Anti-Block](docs/COLLECTION_AND_COOKIES.md) · [Architecture & Hardware](docs/ARCHITECTURE_AND_HARDWARE.md) · [Headless API & Agents Guide](docs/API_AND_HEADLESS_AGENTS.md) · [Release v1.1 Guide](RELEASE_v1.1.md)

`curator` is a modular, local-first web platform designed to collect, segment, deduplicate, annotate, and curate complex visual datasets (from small artist studies to 100 GB+ multi-source datasets).

The web interface defaults to **English (`EN`)** for general public use and includes a built-in language switcher for **Portuguese (`PT-BR`)** in the top navigation bar.

---

## Key Capabilities

- **Automatic Link Extraction & Segmentation:** Paste raw text or upload `.txt`, `.csv`, `.json`, or `.html` files. `curator` normalizes proxy/mirror links (`fxtwitter`/`vxtwitter` → `x.com`, `old.reddit` → `reddit.com`, etc.) and classifies each target into platform + segment (`profile`, `post`, `thread`, `subreddit`, `stories`, `highlights`, `search`, `tag_search`, `collection`, `media`).
- **Dual Collection Engines:**
  - **`gallery-dl` Subprocess Engine:** Powered by the Python `gallery-dl` package (upstream at [codeberg.org/mikf/gallery-dl](https://codeberg.org/mikf/gallery-dl)), supporting 300+ sites with `.json` metadata sidecars and SQLite incremental archives.
  - **9 Native Booru / JSON Adapters** (compatible with Dataset-Curation-Tool workflows):
    - `e621 JSON API` (`e621`)
    - `e926 JSON API` (`e926`)
    - `Danbooru JSON API` (`danbooru`)
    - `Gelbooru DAPI JSON` (`gelbooru`)
    - `Safebooru DAPI JSON` (`safebooru`)
    - `Rule34 DAPI JSON` (`rule34`)
    - `Konachan JSON API` (`konachan`)
    - `Yande.re JSON API` (`yandere`)
    - `Generic JSON Source` (`generic-json`)
- **Per-Platform Cookie & Credential Manager:** Store multiple credential profiles per site (`cookies.txt` Netscape, Cookie-Editor JSON, local browser cookies, or API keys) in `workspace/secrets/cookies/` (`chmod 600`), validate required session cookies & expiry timestamps, and automatically rotate to fallback profiles if a session expires.
- **Polite Anti-Blocking Scheduler:** Concurrency capped at 1 worker per platform, randomized request/download/item jitter, exponential backoff + platform cooldown on HTTP 429, and instant platform pause + user alert on CAPTCHAs/checkpoints.
- **Automatic Scraper Updates on Startup:** Keeps `gallery-dl` and `yt-dlp` updated automatically (`always | daily | weekly | never`, via PyPI `stable` or Codeberg git `nightly`) because social extractors break frequently.
- **Hardware-Adaptive Runtime:** Detects NVIDIA GPUs (`nvidia-smi` VRAM, driver, PCIe generation & lane width), PyTorch CUDA, ONNX Runtime providers, and CPU/RAM, building a fallback chain (`torch-cuda → onnx-cuda → onnx-cpu → torch-cpu`) with an interactive FP32/FP16/BF16 precision benchmark.
- **Sandboxed Workspace Subdivisions:** Separates `library/`, `db/`, `sandbox/<job_id>/`, `captures/<job_id>/`, `secrets/`, `archives/`, `annotations/`, `state/`, and `subsets/`.

---

## Quick Start (Linux & Windows)

```bash
# Linux / macOS:
./install.sh          # Create .venv (Python 3.11), install dependencies & build frontend
./run.sh              # Start FastAPI + React UI on http://0.0.0.0:7870
./repair.sh status    # Check all dependency stacks (PyTorch, ONNX, Hydra, YOLO/SAM, DB)
./repair.sh all       # Auto-repair DB, PyTorch CUDA, Hydra libvips, and ONNX Runtime
./repair.sh gpu       # Run GPU detection + FP32/FP16/BF16 precision benchmark
./stop.sh             # Safely stop curator server (validates process before stopping)

# Windows (CMD / PowerShell):
.\install.bat         # Run install.ps1 (.venv, bootstrap.py, frontend build)
.\run.bat             # Start FastAPI + React UI
.\mcp.bat             # Start CuratorAI MCP Server (stdio)
.\repair.bat status   # Diagnostic & repair parity on Windows
.\stop.bat            # Safely stop curator server on Windows
```

### Environment Variables

| Variable | Values / Default | Purpose |
| :--- | :--- | :--- |
| `CURATOR_INSTALL_TORCH` | `auto` (default), `cu128`, `cu130`, `cpu`, `skip` | Selects PyTorch wheel index during `./install.sh` or `./repair.sh` |
| `CURATOR_ENV_BACKEND` | `auto` (default), `conda`, `uv` | Chooses Conda (`environment.yml`) or `uv` (`.venv`) |
| `CURATOR_WORKSPACE` | `./workspace` | Root path for isolated workspace folders |
| `CURATOR_LIBRARY_PATH` | `<workspace>/library` | Optional separate disk path for large raw media libraries (while keeping SQLite WAL on fast native `ext4`) |
| `CURATOR_PORT` | `7870` | HTTP port for the web UI and REST/SSE API |
| `CURATOR_CPU_WORKERS` | `4` (default, min `1`) | Number of isolated CPU worker threads in the Concurrency Control Plane (also configurable via API & Settings UI) |

---

## AI Agents, Headless CLI & CuratorAI MCP Server

`curator` is built for autonomous AI agents as well as interactive human curation. Every capability is accessible via REST (`/api/agent/manifest`), headless CLI (`python -m curator ...` / `scripts/models/*.py`), and the official **CuratorAI MCP Server** (`./mcp.sh`):

```bash
# Verify all 20 vision & classical ML models + VLM providers (CLI + weights check or live inference):
./.venv/bin/python -m curator selftest --mode check
./.venv/bin/python -m curator selftest --mode infer

# Invoke any vision or classical ML model directly in JSON:
./.venv/bin/python -m curator model list
./.venv/bin/python -m curator model redrocket-hydra-3.5 --path /path/to/image.png

# Launch CuratorAI MCP Server (stdio transport for Claude Code / Cursor / Antigravity / Gemini CLI):
./mcp.sh
```

See [docs/API_AND_HEADLESS_AGENTS.md](docs/API_AND_HEADLESS_AGENTS.md) and [CURATOR_MCP_CARD.md](CURATOR_MCP_CARD.md) for `mcpServers` JSON configuration and the full list of 27 MCP tools, 4 MCP resources, and REST endpoints.

---

## Screenshots

| Dashboard | Library, Aliases & Subsets |
| :---: | :---: |
| ![Dashboard](docs/screenshots/01_dashboard.png) | ![Library](docs/screenshots/04_library.png) |

| Watermark Removal & QA | Sandbox (Upscale Preview) |
| :---: | :---: |
| ![Watermark QA](docs/screenshots/05_watermark_qa.png) | ![Sandbox](docs/screenshots/07_sandbox_upscale.png) |

| Models & Environments | External VLM Providers |
| :---: | :---: |
| ![Models & Environments](docs/screenshots/08_models_environments.png) | ![External Providers](docs/screenshots/09_external_providers.png) |

*(Additional views available in `docs/screenshots/`: `02_collect.png`, `03_jobs.png`, `06_pipeline.png`.)*

---

## Tools, Operational Capacity & Benchmarks

> **Legend:** `✅ Implemented` (bundled/ready in repo) · `⬇️ External Weights` (requires model download in **Models & Environments**) · `🧪 Experimental` (archived/on-demand) · `📊 Measured` (observed on validation machine) · `📐 Estimated` (extrapolation)

### 1. Inventory of Vision Tools, Models, REST Endpoints & MCP Tools

#### A. Classification, Quality & Traditional ML
| Tool / Model ID | Status | Backend (Preferred → Fallback) | REST Endpoints | MCP Tools | Dependencies & Notes |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Pre-Fly Ensemble** (`domain-classifier`: SigLIP-384 + DINOv2-Large) | ✅ | GPU (CUDA) → CPU | `POST /api/prefly/run`, `GET /api/prefly/results`, `POST /api/models/callable/domain-classifier/invoke` | `curator_run_vision_model` | Bundled 1.9 MB heads auto-seeded; downloads HF backbones on first run |
| **5-Axis Multimodal DAG** (`decision_engine.py`) | ✅ | GPU (VRAM Pool) → CPU / VLM | `POST /api/vision/classify`, `POST /api/vision/batch-classify` | `curator_multimodal_classify` | Combines Pre-Fly, UI chrome, OCR, YOLO/SAM, optional VLM arbitration |
| **Aesthetic & Quality Scorer** (`aesthetic-quality`) | ⬇️ | GPU (CUDA) → CPU | `POST /api/models/callable/aesthetic-quality/invoke` | `curator_run_vision_model` | `cafeai/cafe_aesthetic` (`pytorch_model.bin`, 359 MB) |
| **Random Forest Meta-Classifier** (`random-forest-classifier`) | ✅ | GPU (`cuML` if installed) → CPU (`scikit-learn`) | `POST /api/classical/random-forest/train`, `POST /api/classical/random-forest/predict` | `curator_run_vision_model` | `scikit-learn`; `0 MB` VRAM on CPU; `joblib` mtime cache |
| **K-Nearest Neighbors** (`knn-embedding-classifier`) | ✅ | GPU (`PyTorch CUDA`) → CPU (`scikit-learn`) | `POST /api/classical/knn/train`, `POST /api/classical/knn/predict` | `curator_run_vision_model` | Cost-aware GPU threshold (`min_items_for_gpu=32`), automatic CPU fallback |
| **Isolation Forest Anomaly** (`isolation-forest-anomaly`) | ✅ | CPU (`scikit-learn`) | `POST /api/classical/isolation-forest/train`, `POST /api/classical/isolation-forest/predict` | `curator_run_vision_model` | Unsupervised outlier detection; `0 MB` VRAM |

#### B. Tagging, Captioning, Embeddings, OCR & Deduplication
| Tool / Model ID | Status | Backend | REST Endpoints | MCP Tools | Dependencies & Notes |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **RedRocket Hydra 3.5** (`redrocket-hydra-3.5`) | ⬇️ | GPU (PyTorch + `pyvips`) | `POST /api/models/callable/redrocket-hydra-3.5/invoke` | `curator_run_vision_model` | 8,886 tags (`hydra-3.5.safetensors`, 1.0 GB) |
| **JTP-3** (`jtp-3`) | ⬇️ | GPU (PyTorch) | `POST /api/models/callable/jtp-3/invoke` | `curator_run_vision_model` | SigLIP-384 tagger (`1.7 GB` + `957 MB`) |
| **WD-v3 ONNX** (`wd-v3-onnx`) | ⬇️ | GPU (`onnxruntime-gpu`) → CPU | `POST /api/models/callable/wd-v3-onnx/invoke` | `curator_run_vision_model` | EVA02-Large ONNX (`1.2 GB`), fast batch tagging |
| **SigLIP2 / DINOv2 Embeddings** (`siglip2-embeddings`, `dinov2-embeddings`) | ⬇️ | GPU (CUDA) → CPU | `POST /api/models/callable/{id}/invoke` | `curator_run_vision_model` | `1024d` L2-normalized vectors + FAISS search |
| **RapidOCR** (`rapidocr`) | ⬇️ | CPU / ONNX | `POST /api/models/callable/rapidocr/invoke` | `curator_run_vision_model` | PP-OCRv6 ONNX (`~31 MB` total) |
| **Perceptual Hash** (`phash-perceptual-hash`) | ✅ | CPU (`imagehash` + Pillow) | `POST /api/classical/phash`, `POST /api/dedup/3level` | `curator_dedup_3level`, `curator_run_vision_model` | 64-bit `pHash`/`dHash` + Hamming clustering (`0 MB` VRAM) |
| **External / Local VLM** (`vlm-provider`) | ⬇️ | LAN / Cloud OpenAI API | `POST /api/providers/{id}/infer` | `curator_vlm_analyze` | Ollama, `llama.cpp`, LM Studio, BeaverAI, OpenRouter, etc. |

#### C. Detection, Segmentation, Watermark Removal & Upscaling
| Tool / Model ID | Status | Backend | REST Endpoints | MCP Tools | Dependencies & Notes |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **YOLOv11 BBox / Face** (`yolo-v11-bbox`, `yolo-character-face`) | ⬇️ | GPU (CUDA) → CPU | `POST /api/models/callable/{id}/invoke` | `curator_run_vision_model` | `ultralytics` (`yolo11m.pt`, `character-face.pt`) |
| **SAM-HQ & Smart Crop** (`sam-hq`, `region_analyzer.py`) | ⬇️ | GPU (CUDA) → CPU | `POST /api/smart-crop/propose`, `POST /api/smart-crop/decide` | `curator_smart_crop_propose`, `curator_smart_crop_decide` | Copy-on-Write lineage + 1-click rollback |
| **MediaPipe Landmarks** (`mediapipe-landmarks`) | ✅ | CPU | `POST /api/models/callable/mediapipe-landmarks/invoke` | `curator_run_vision_model` | Pose/face/hand landmarks |
| **YOLO11x Watermark + LaMa Inpainting** (`yolo11x-watermark`, `lama-inpainting`) | ⬇️ | GPU (CUDA + ONNX) → CPU | `POST /api/watermark/preview`, `POST /api/watermark/apply` | `curator_watermark_preview`, `curator_run_vision_model` | `yolo11x_watermark.pt` (110 MB) + `inpainting_lama_2025jan.onnx` (89 MB) |
| **Upscaler Service** (`fsr-cas-cpu`, `fsr-1.0`, `lanczos`, `bicubic`) | ✅ / ⬇️ | CPU (`fsr-cas-cpu`) / Wine (`fsr-1.0`) | `GET /api/upscale/engines`, `POST /api/upscale`, `POST /api/models/fsr/install` | `curator_upscale_image` | `fsr-1.0` uses transactional install, `WINEPREFIX` lock, and auto-fallback to `fsr-cas-cpu` |

#### D. Control Plane, Governance & Orchestration (`130` REST endpoints · `27` MCP tools · `4` MCP resources)
- **Control Plane & Concurrency:** `GET /api/concurrency/status`, `GET/PATCH /api/concurrency/config`, `GET /api/tasks`, `GET /api/tasks/{id}`, `POST /api/tasks/{id}/cancel`, `GET /api/gpu/leases` · MCP: `curator_concurrency_status`, `curator_task_control` (with thin HTTP proxy to local server + standalone SQLite/file-lock fallback).
- **Curation, Lineage & Eval:** Metagroups (`POST /api/metagroups/query`, `/apply` · `curator_metagroup`), Lineage (`GET /api/assets/{id}/versions`, `/rollback` · `curator_asset_lineage`), Tombstone Retention (`POST /api/retention/purge` · `curator_retention_purge`), Eval Splits (`curator_eval_ground_truth`), Pipelines (`GET /api/pipeline/runs`, `POST /api/pipeline/run` · `curator_pipeline`).

---

### 2. Validation Machine Specifications (`📊 Measured Environment`)

| Component | Measured Value |
| :--- | :--- |
| **OS / Kernel** | Rocky Linux 9.9 (Blue Onyx) · Linux `5.14.0-741.35.1.el9_9.x86_64` |
| **CPU** | Intel Core i5-11400H @ 2.70 GHz (`6` physical cores / `12` logical threads) |
| **System RAM** | `31,612.7 MB` (~30.87 GiB) |
| **GPU (`nvidia-smi` / NVML)** | `cuda:0` — `NVIDIA CMP 170HX` (`65,536 MiB` VRAM, Driver `610.43.02`, PCIe Gen `2.0 × 4`) |
| **ROCm** | Not installed / N/A (NVIDIA CUDA host) |
| **Python & Core Stack** | Python `3.11.18`, PyTorch `2.11.0+cu128`, CUDA `12.8`, ONNX Runtime GPU `1.22.0`, `scikit-learn 1.9.1`, `FastAPI 0.170.0`, `OpenCV 5.1.0`, `pyvips 3.2.0` (`libvips 8.18.8`), `FastMCP 4.2.11`, `gallery-dl 1.32.23`, `yt-dlp 2026.12.12` |
| **Control Plane Pools** | `cpu=4` workers (configurable, min `1`), `io=4`, `external=2`, `gpu=1`, `ram_reserve_mb=512`, `gpu_preferred=true`, `effective_internal_threads=3` |

---

### 3. Concurrency & Resource Benchmarks (`📊 Measured`)

Measured with `psutil` (100 ms tree sampling) + `nvidia-smi` (real NVML VRAM) over 120 real images (4 classes × 30) in fast local `/tmp` (`experiments/classical_ml_benchmark/bench_load_and_resources.py`):

#### Individual Tool Resource Profiles (`📊 Measured`)
| Tool / Operation | Batch | Elapsed | Throughput | RAM Peak (Δ) | VRAM Δ (`cuda:0`) | CPU Avg / Peak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `random-forest` (train) | 120 imgs | `5.18s` *(+26s CIFS cold import)* | `23.2 img/s` | `455.5 MB` (`+299 MB`) | `0.0 MB` | `34.2% / 176.4%` |
| `knn` (train) | 120 imgs | `2.81s` | `42.8 img/s` | `475.8 MB` (`+139 MB`) | `0.0 MB` | `103.1% / 114.3%` |
| `isolation-forest` (train) | 120 imgs | `3.14s` | `38.2 img/s` | `587.3 MB` (`+124 MB`) | `0.0 MB` | `102.5% / 112.4%` |
| `random-forest` (predict) | 40 imgs | `0.94s` | `42.5 img/s` | `464.4 MB` (`+0.0 MB`) | `0.0 MB` | `97.9% / 107.8%` |
| `knn` (predict, CPU) | 40 imgs | `0.96s` | `41.8 img/s` | `536.2 MB` (`+72 MB`) | `0.0 MB` | `96.5% / 114.4%` |
| `isolation-forest` (predict) | 40 imgs | `0.93s` | `43.2 img/s` | `464.5 MB` (`+0.0 MB`) | `0.0 MB` | `103.6% / 113.0%` |
| `phash` (hash + cluster) | 40 imgs | `1.47s` | `27.3 img/s` | `560.9 MB` (`+96 MB`) | `0.0 MB` | `95.4% / 111.2%` |

#### Progressive Concurrency Ramp — Before (`cpu=2`) vs. After (`cpu=4` + `joblib` cache) (`📊 Measured`)
| Concurrency (`N`, 12 imgs/req) | Baseline (`cpu=2`) Throughput / p95 | Updated (`cpu=4` + cache) Throughput / p95 | CPU Peak (`cpu=4`) | Errors / 429 |
| :---: | :---: | :---: | :---: | :---: |
| **N = 1** | `39.3 img/s` · `0.305s` | `40.7 img/s` · `0.294s` | `113%` | `0 / 0` |
| **N = 2** | `69.4 img/s` · `0.345s` | `58.8 img/s` · `0.408s` | `203%` | `0 / 0` |
| **N = 4** | `64.4 img/s` · `0.744s` | **`86.2 img/s` · `0.556s`** (`+33.9%`) | `391%` | `0 / 0` |
| **N = 8** | `68.8 img/s` · `1.391s` | **`112.0 img/s` · `0.856s`** (`+62.8%`) | `408%` | `0 / 0` |
| **N = 16** | `67.0 img/s` · `2.858s` | **`118.5 img/s` · `1.611s`** (`+76.9%`) | `408%` | `0 / 0` |
| **N = 32** | `69.5 img/s` · `5.370s` | **`123.3 img/s` · `3.018s`** (`+77.4%`, `-43.8%` p95) | `435%` | `0 / 0` |

- **Functional & Concurrency Tests (`16/16 passed`):** verified atomic JSON writes, `joblib` mtime cache invalidation, idempotent concurrent training, dead-PID task & GPU lease recovery, RAM admission rejection (`ResourceBudgetError`), cancellation resource release, GPU→CPU fallback when GPU lease is held, and real CUDA VRAM allocation + `matmul` via `scripts/simulate_load.py`.

---

### 4. Real End-to-End Pipeline Experiment (`📊 Measured`) & Scale Projections (`📐 Estimated`)

**Selection & Protocol (ephemeral, non-destructive, `/tmp` cleaned after run):**
- Randomly sampled **`1,000`** active images (`random.Random(42)`) from **`37,529`** available images in `curator.db` without modifying any original file.
- Executed all stages **end-to-end in the exact production order** (`Pre-Fly → Watermark Removal → Tagging on cleaned images`) on `NVIDIA CMP 170HX` (`cuda:0`), with `0` failures, comparing **WD-v3 ONNX** and **RedRocket Hydra 3.5** on the exact same 1,000 post-watermark images:

| Pipeline Stage | Model / Backend | Scope (`📊 Measured`) | Measured Time | Throughput | CPU (avg / peak) | GPU (avg / peak) | RAM Peak | VRAM Δ (`cuda:0`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Pre-Fly** | `SigLIP-384 + DINOv2-Large` (`bs=64`, `bfloat16`, 4 decode threads) | **1,000 / 1,000** | **`136.52s`** (`2.3 min`) | **`7.32 img/s`** | `14.2% / 50.5%` | `13.7% / 100.0%` | `4,110 MB` | `+5,654 MB` | `896` art / `104` slop (`1.68×` faster than single-thread FP16 baseline) |
| **2. Watermark Removal** | `yolo11x_watermark.pt` (`bs=32`) + `big-lama.pt` (`cuda_torchscript`, CPU ONNX fallback) | **1,000 / 1,000** | **`186.02s`** (`3.1 min`) | **`5.38 img/s`** | `8.8% / 18.3%` | `30.0% / 100.0%` | `5,297 MB` | `+32,947 MB`\* | Runs **before tagging** (`521/1,000 = 52.1%` cleaned). **`8.04×` faster** than CPU LaMa ONNX (`1,495.75s` / `24.9 min`) |
| **3A. Tagging (WD-v3)** | `wd-v3-onnx` (EVA02-Large ONNX CUDA, `bs=32`, 4 decode threads) | **1,000 / 1,000** | **`88.93s`** (`1.5 min`) | **`11.24 img/s`** | `15.4% / 25.9%` | `42.1% / 100.0%` | `5,494 MB` | `+19,781 MB`\* | Tag-based captioning (`0` errors). **`1.88×` faster** than `bs=1` (`166.96s`) |
| **3B. Tagging (Hydra 3.5)** | `RedRocket Hydra 3.5` (PyTorch CUDA, `bs=32`, 4 workers) | **1,000 / 1,000** | **`108.19s`** (`1.8 min`) | **`9.24 img/s`** | `15.8% / 48.0%` | `24.2% / 100.0%` | `8,544 MB` | `+18,729 MB`\* | Comparative tagger (`0` errors; `+19.26s` vs WD-v3 on 1,000 imgs) |
| **Total (com WD-v3)** | `Pre-Fly + Watermark (GPU) + WD-v3` | **1,000 / 1,000** | **`411.48s`** (**`6.9 min`**) | **`2.43 img/s`** | `8.8%–15.4%` avg | `13.7%–42.1%` avg | `5,494 MB` | `+32,947 MB`\* | **`4.60×` faster** than CPU-LaMa baseline (`1,892.16s` / `31.5 min`) |
| **Total (com Hydra 3.5)** | `Pre-Fly + Watermark (GPU) + Hydra 3.5` | **1,000 / 1,000** | **`430.74s`** (**`7.2 min`**) | **`2.32 img/s`** | `8.8%–15.8%` avg | `13.7%–30.0%` avg | `8,544 MB` | `+32,947 MB`\* | **`4.39×` faster** than CPU-LaMa baseline (`1,892.16s` / `31.5 min`) |

*\*At `--batch-size 32`, `YOLO11x` peaked at `+32.9 GB` VRAM and `WD-v3`/`Hydra 3.5` at `+18.7–19.8 GB` VRAM on the 64 GB `CMP 170HX`. On 8–16 GB GPUs, use `--batch-size 4` or `8`. When CUDA or `big-lama.pt` is unavailable, LaMa automatically falls back to `inpainting_lama_2025jan.onnx` on CPU (`~24.9 min` per 1,000 imgs with 4 CPU workers).*

#### Extrapolated Projections (`📐 Estimated` — Linear Sequential Approximation)
> **Assumptions:** Single `NVIDIA CMP 170HX` GPU, sequential stage execution (`Pre-Fly → Watermark Removal (GPU big-lama.pt, bs=32) → Tagging (WD-v3 or Hydra 3.5, bs=32)`), `~52%` watermark inpainting hit rate, same image resolution distribution, and local ext4 I/O. Does **not** account for disk I/O contention, thermal throttling, or filtering slop in Pre-Fly before Stage 2/3 (which would reduce Stage 2/3 volume by ~10–30%).

| Dataset Size | 1. Pre-Fly (`7.32 img/s`) | 2. Watermark GPU (`5.38 img/s`) | 3A. WD-v3 (`11.24 img/s`) | 3B. Hydra 3.5 (`9.24 img/s`) | Total c/ WD-v3 (`📐 Est.`) | Total c/ Hydra 3.5 (`📐 Est.`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1,000 imgs** | `2.3 min` *(medido)* | `3.1 min` *(medido)* | `1.5 min` *(medido)* | `1.8 min` *(medido)* | **`6.9 min`** *(medido)* | **`7.2 min`** *(medido)* |
| **5,000 imgs** | `~11.4 min` | `~15.5 min` | `~7.4 min` | `~9.0 min` | **`~34.3 min`** | **`~35.9 min`** |
| **10,000 imgs** | `~22.8 min` | `~31.0 min` | `~14.8 min` | `~18.0 min` | **`~1h 09m`** | **`~1h 12m`** |
| **50,000 imgs** | `~1h 54m` | `~2h 35m` | `~1h 14m` | `~1h 30m` | **`~5h 43m`** | **`~5h 59m`** |
| **100,000 imgs** | `~3h 48m` | `~5h 10m` | `~2h 28m` | `~3h 00m` | **`~11h 26m`** | **`~11h 58m`** |

---

## Running Tests

```bash
./.venv/bin/pytest tests -v
```

---

## License

Released under the [MIT License](LICENSE).

---

## Roadmap

- **Phase 0 & 1 (Completed):** Adaptive hardware detection, isolated workspace layout, resumable job scheduler, social & booru scraping (`gallery-dl` + 9 native JSON adapters), link segmentation, cookie manager with rotation, anti-blocking & alerts, auto-updater, bilingual web UI (`EN` / `PT-BR`).
- **Phase 2–3:** High-speed keyboard triage UI (virtualized grid) + SigLIP2/FAISS vector near-duplicate clustering.
- **Phase 4–5:** Pluggable vision stages (Art vs Photo/Meme/Screenshot domain classifier, Ultralytics YOLO detection/smart-crop, OCR/PII detection) + VRAM-resident **RedRocket Hydra 3.5** autotagger.
- **Phase 6–8:** Declarative YAML bucket rule engine, local LLM/VLM refinement (Ollama / `llama.cpp` / vLLM), and snapshot export (`.txt`, Parquet, WebDataset, Hugging Face Hub + Dataset Card).
- **Long-Term Roadmap:**
  - **Cross-Platform Compression-Resilient Deduplication** (matching an artist's uncompressed/lightly compressed X uploads against heavily recompressed/resized Instagram uploads while preserving both origin records).
  - **Agentic Graph Functionality** (visual node workflow editor orchestrating collection, vision stages, rules, LLMs, and exports).

---

## ⚠️ Disclaimer — Session Tokens, Cookies, Third-Party Licenses & Account Ban Risk

> **READ CAREFULLY BEFORE USING:**
>
> 1. **Account & Ban Risk:** Using personal accounts, browser profiles, session cookies (such as `auth_token`, `ct0`, `sessionid`, `PHPSESSID`), or session tokens for automated web scraping may violate the Terms of Service of certain websites (including X/Twitter, Instagram, Pixiv, Reddit, and others). Platforms actively detect automated access patterns and **may impose rate-limits, temporary locks, security checkpoints, shadowbans, or permanent account bans** — even when polite randomized delays are enabled.
> 2. **Protect Primary Accounts:** **Never use an irreplaceable primary or personal account** for automated scraping. Users must understand and accept this risk before continuing.
> 3. **No Circumvention of Security Gates:** `curator` **never** solves, clicks through, or bypasses CAPTCHAs, proof-of-work challenges, or anti-bot gates. Whenever a platform triggers a human verification challenge, `curator` immediately pauses that platform and alerts you so you can decide how to proceed in your own browser.
> 4. **Responsible Data Use:** Respect artists' rights, opt-out/removal requests, privacy laws (PII removal), and source rules.
> 5. **Third-Party Libraries, Models & Crawlers:** Because `curator` integrates external libraries, vision/AI models, and crawlers, not all importable or downloadable components share the same license as `curator` (MIT). Certain models, weights, or tools are not bundled and must be downloaded separately via **Models & Environments** in the Web UI (after reviewing their respective licenses).

On first launch, the web UI displays an interactive **Risk Notice & Acknowledgment Gate** that must be accepted before continuing, and can be reviewed anytime via the **⚠ Risk Notice** button.
