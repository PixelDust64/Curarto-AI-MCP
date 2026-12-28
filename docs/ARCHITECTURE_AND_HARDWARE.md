# Architecture, Adaptive Hardware & Workspace Guide

## 1. Hardware Adaptation & Fallback Chain

Inspired by Dataset-Curation-Tool's multi-environment scripts (`environment.yml`, `install.sh`, `verify_gpu.sh`, `repair_cuda_torch.sh`, `repair_onnxruntime.py`), `curator` adapts automatically to each machine:

1. **Environment Backend (`scripts/env.sh`):**
   - Uses **Conda** (`environment.yml` with `conda-forge` `libvips`, `pyvips`, `ffmpeg`, `opencv`) when Conda/Miniforge is installed.
   - Automatically falls back to **`uv`** (`.venv` with CPython 3.11) when Conda is not present.
2. **Backend Fallback Order (`curator/hardware.py`):**
   - `torch-cuda` → `onnx-cuda` (`CUDAExecutionProvider`) → `onnx-cpu` (`CPUExecutionProvider`) → `torch-cpu`.
   - `scripts/repair_onnxruntime.py` ensures `onnxruntime-gpu` and CPU `onnxruntime` are never installed simultaneously in the same environment.
3. **PCIe Bandwidth & Mining/Compute GPUs (e.g. NVIDIA CMP 170HX):**
   - `curator/hardware.py` queries `nvidia-smi` for VRAM, driver version, **current/max PCIe generation and lane width**, temperature, and power limit.
   - When narrow PCIe links (such as PCIe Gen2 x4) are detected, `curator` flags `keep_models_resident = true` so vision/tagging models stay loaded in VRAM rather than paying repeated host-to-device transfer penalties.
   - Instead of hardcoding precision assumptions by GPU name, `POST /api/hardware/benchmark` (`./verify_gpu.sh --benchmark`) measures real `FP32`, `FP16`, and `BF16` matrix-multiplication throughput on the active device and caches the optimal precision in `workspace/state/benchmark.json`.

---

## 2. Isolated Workspace Architecture

All runtime files are isolated inside `workspace/` (configurable via `CURATOR_WORKSPACE`), preventing pollution of source code or user folders:

```text
workspace/
├── config/
│   ├── settings.yaml            # Global server, path, scraper update, and disclaimer settings
│   ├── platforms.yaml           # User overrides for per-platform jitter and cooldowns
│   └── gallery-dl/              # Isolated JSON configs generated per job item
├── secrets/
│   └── cookies/<platform>/      # Netscape cookies.txt files (chmod 600)
├── db/
│   └── curator.db               # SQLite database in WAL mode
├── library/
│   └── raw/<platform>/<author>/ # Canonical immutable media + _meta/*.json sidecars
├── archives/                    # Incremental SQLite archives (gallery-dl & booru_archive)
├── sandbox/
│   └── <job_id>/item_<id>/      # Temporary staging folder before integrity & SHA-256 ingestion
├── captures/
│   └── <job_id>/item_<id>.log   # Raw scraper stdout/stderr & HTTP error evidence
├── annotations/                 # Bounding boxes, masks, and human review artifacts
├── state/
│   ├── summary.json             # Global asset/platform counts & byte totals
│   └── benchmark.json           # Cached precision benchmark results
├── subsets/
│   └── <slug>/manifest.json     # Named dataset subsets exported from filters or selections
├── cache/thumbs/                # Sharded 320px WebP thumbnails (<sha[:2]>/<sha>.webp)
├── exports/                     # Training/Hugging Face export packages
├── models/                      # Local weights (YOLO, SigLIP2, ONNX taggers)
└── tools/                       # Managed external repos (e.g. RedRocket/Hydra)
```

### Multi-Disk Recommendation (ext4 + Secondary Storage)
SQLite in `WAL` mode relies on reliable shared-memory/locking semantics and performs best on native Linux filesystems (`ext4`, `xfs`, `btrfs`). If your bulk storage drive uses FUSE/NTFS (`fuseblk`, e.g., `/mnt/Linux`), keep `workspace/db/` on `/` (`ext4`) and set `paths.library` (in the **System** tab or `CURATOR_LIBRARY_PATH`) to the larger drive.

---

## 3. Exact Deduplication & Multi-Origin Tracking

During ingestion (`curator/ingest.py`):
1. Every staged file is hashed (`SHA-256`) and decoded with Pillow (`exif_transpose` + integrity verification + WebP thumbnail generation). Corrupted/truncated downloads are discarded before entering `library/`.
2. If an identical `SHA-256` already exists in `assets`, the duplicate file is **not** stored twice on disk; instead, a new row is added to `asset_origins` linking the new `platform`, `author`, `post_id`, `post_url`, `text`, and `tags` to the existing `asset_id`.

---

## 4. Long-Term Technical Roadmap

### Cross-Platform Compression-Resilient Deduplication
When an artist posts the same illustration on both **X (Twitter)** and **Instagram**, cryptographic hashes (`SHA-256`) will differ because Instagram resizes and re-encodes images with different JPEG quantization tables (and sometimes crops aspect ratios).  
In the upcoming deduplication stage:
- Artist profiles across platforms can be linked under a shared `artist_identity`.
- Candidate pairs are retrieved in $O(N \log N)$ via **SigLIP2 / DINOv2 embeddings** in FAISS + multi-scale perceptual hashes, then verified geometrically (aspect-ratio/crop check + SSIM at normalized resolution).
- The highest-fidelity file (highest resolution / lowest compression artifacts) becomes the canonical asset while preserving metadata and post URLs from both platforms.

### Agentic Graph Functionality
Planned as an advanced orchestration layer on top of `curator`'s job queue and `Stage` interface: a visual node-based workflow editor allowing users to wire custom DAGs (Collection → Domain Filter → YOLO Smart-Crop → Hydra 3.5 Tagging → VLM Second-Opinion → Rule Bucket → HF Export) with explicit approval gates and dry-run previews.
