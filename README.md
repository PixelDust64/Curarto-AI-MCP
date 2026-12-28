# curator — Local-First Dataset Scraping, Segmentation & Curation Platform

> **Languages:** English (Default) · [Português (BR)](docs/README.pt-BR.md)  
> **Documentation:** [Collection, Cookies & Anti-Block](docs/COLLECTION_AND_COOKIES.md) · [Architecture & Hardware](docs/ARCHITECTURE_AND_HARDWARE.md) · [Headless API & Agents Guide](docs/API_AND_HEADLESS_AGENTS.md)

`curator` is a modular, local-first web platform designed to collect, segment, deduplicate, annotate, and curate complex visual datasets (from small artist studies to 100 GB+ multi-source datasets).

The web interface defaults to **English (`EN`)** for general public use and includes a built-in language switcher for **Portuguese (`PT-BR`)** in the top navigation bar.

---

## ⚠️ Disclaimer — Session Tokens, Cookies & Account Ban Risk

> **READ CAREFULLY BEFORE USING AUTHENTICATED SCRAPING:**
>
> 1. **Account & Ban Risk:** Using personal accounts, browser profiles, session cookies (such as `auth_token`, `ct0`, `sessionid`, `PHPSESSID`), or session tokens for automated web scraping may violate the Terms of Service of certain websites (including X/Twitter, Instagram, Pixiv, Reddit, and others). Platforms actively detect automated access patterns and **may impose rate-limits, temporary locks, security checkpoints, shadowbans, or permanent account bans** — even when polite randomized delays are enabled.
> 2. **Protect Primary Accounts:** **Never use an irreplaceable primary or personal account** for automated scraping. Users must understand and accept this risk before continuing.
> 3. **No Circumvention of Security Gates:** `curator` **never** solves, clicks through, or bypasses CAPTCHAs, proof-of-work challenges, or anti-bot gates. Whenever a platform triggers a human verification challenge, `curator` immediately pauses that platform and alerts you so you can decide how to proceed in your own browser.
> 4. **Responsible Data Use:** Respect artists' rights, opt-out/removal requests, privacy laws (PII removal), and source rules.

On first launch, the web UI displays an interactive **Risk Notice & Acknowledgment Gate** that must be accepted before continuing, and can be reviewed anytime via the **⚠ Risk Notice** button.

---

## Key Capabilities

- **Automatic Link Extraction & Segmentation:** Paste raw text or upload `.txt`, `.csv`, `.json`, or `.html` files. `curator` normalizes proxy/mirror links (`fxtwitter`/`vxtwitter` → `x.com`, `old.reddit` → `reddit.com`, etc.) and classifies each target into platform + segment (`profile`, `post`, `thread`, `subreddit`, `stories`, `highlights`, `search`, `tag_search`, `collection`, `media`).
- **Dual Collection Engines:**
  - **`gallery-dl` Subprocess Engine:** Powered by the Python `gallery-dl` package (active upstream at [codeberg.org/mikf/gallery-dl](https://codeberg.org/mikf/gallery-dl); note that the old GitHub mirror is unmaintained), supporting 300+ sites with `.json` metadata sidecars and SQLite incremental archives.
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

## Quick Start (Linux)

```bash
# 1. Start right away (automatically creates Python 3.11 environment, downloads all
#    CUDA/ONNX/Hydra/YOLO/SAM/Scraper dependencies, builds frontend, and launches server):
./run.sh

# Or run the full standalone installer explicitly beforehand:
./install.sh

# Unified diagnostic & repair helper (replaces 20+ separate scripts):
./repair.sh status     # Check all dependency stacks (PyTorch, ONNX, Hydra, YOLO/SAM, DB)
./repair.sh all        # Auto-repair DB, PyTorch CUDA, Hydra libvips, and ONNX Runtime
./repair.sh gpu        # Run GPU detection + FP32/FP16/BF16 precision benchmark

# Stop the server:
./stop.sh
```

### Environment Variables

| Variable | Values / Default | Purpose |
| :--- | :--- | :--- |
| `CURATOR_INSTALL_TORCH` | `auto` (default), `cu128`, `cu130`, `cpu`, `skip` | Selects PyTorch wheel index during `./install.sh` or `./repair_cuda_torch.sh` |
| `CURATOR_ENV_BACKEND` | `auto` (default), `conda`, `uv` | Chooses Conda (`environment.yml`) or `uv` (`.venv`) |
| `CURATOR_WORKSPACE` | `./workspace` | Root path for isolated workspace folders |
| `CURATOR_LIBRARY_PATH` | `<workspace>/library` | Optional separate disk path for large raw media libraries (while keeping SQLite WAL on fast native `ext4`) |
| `CURATOR_PORT` | `7870` | HTTP port for the web UI and REST/SSE API |

---

## AI Agents, Headless CLI & CuratorAI MCP Server

`curator` is built for autonomous AI agents as well as interactive human curation. Every capability is accessible via REST (`/api/agent/manifest`), headless CLI (`python -m curator ...` / `scripts/models/*.py`), and the official **CuratorAI MCP Server** (`./mcp.sh`):

```bash
# Verify all 15 vision models & VLM providers (CLI + weights check or live inference):
./.venv/bin/python -m curator selftest --mode check
./.venv/bin/python -m curator selftest --mode infer

# Invoke any vision model directly in JSON:
./.venv/bin/python -m curator model list
./.venv/bin/python -m curator model redrocket-hydra-3.5 --path /path/to/image.png

# Launch CuratorAI MCP Server (stdio transport for Claude Code / Cursor / Antigravity / Gemini CLI):
./mcp.sh
```

See [docs/API_AND_HEADLESS_AGENTS.md](docs/API_AND_HEADLESS_AGENTS.md) and [CURATOR_MCP_CARD.md](CURATOR_MCP_CARD.md) for `mcpServers` JSON configuration and the full list of 25 MCP tools, 4 MCP resources, and REST endpoints.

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
