# Release v1.1 — Guia de Publicação e Notas da Versão

Este documento reúne o checklist de validação, os comandos Git para commit/tag e o texto pronto das Release Notes para publicar a **versão `v1.1`** do `curator`.

---

## 1. Checklist Pré-Release

Antes de criar o commit e a tag, confirme os itens abaixo:

- [ ] **Sem segredos nem dados locais no diff:** verifique com `git status` que `.env`, `workspace/`, `experiments/`, cookies, bancos `.db` e pesos pesados (`*.pt`, `*.onnx`, `*.safetensors`) não aparecem como rastreados (exceto os cabeçalhos leves de Pre-Fly em `backend/curator/bundled_models/prefly/*.pt`).
- [ ] **Suíte de testes passando:**
  ```bash
  CURATOR_SKIP_TOOL_UPDATE=1 ./.venv/bin/pytest tests -v
  ```
- [ ] **Build do frontend sem erros de TypeScript:**
  ```bash
  cd frontend && npm run build && cd ..
  ```
- [ ] **Versões conferidas:**
  - `pyproject.toml`: `version = "1.1.1"` (ou ajuste para `"1.1.0"` se preferir tag `v1.1.0`)
  - `backend/curator/__init__.py`: `__version__ = "1.1.1"`

---

## 2. Comandos para Commit, Tag e Push

```bash
# 1. Revisar arquivos modificados e novos
git status
git diff --stat

# 2. Adicionar todas as alterações válidas ao stage
git add -A

# 3. Confirmar que nenhum arquivo sensível ou temporário entrou no stage
git status --short

# 4. Criar o commit da release v1.1
git commit -m "release: v1.1 — unified concurrency plane, GPU pipeline acceleration & classical ML suite"

# 5. Criar tag anotada (use v1.1.0 ou v1.1.1 conforme a versão em pyproject.toml)
git tag -a v1.1.0 -m "Curator v1.1 — Unified Concurrency, GPU Pipeline (4.6x faster) & Classical ML"

# 6. Enviar branch e tag para o repositório remoto
git push origin main
git push origin v1.1.0
```

---

## 3. Publicar a Release no GitHub

### Opção A — Via GitHub CLI (`gh`)

```bash
gh release create v1.1.0 \
  --title "Curator v1.1 — Unified Concurrency, GPU Pipeline Acceleration & Classical ML" \
  --notes-file RELEASE_v1.1.md
```

*(Dica: se preferir publicar apenas o bloco de Release Notes abaixo, copie a Seção 4 na interface web do GitHub ou salve-a em um arquivo temporário para `--notes-file`.)*

### Opção B — Via Interface Web do GitHub

1. Acesse **Releases → Draft a new release** no repositório.
2. Em **Choose a tag**, selecione `v1.1.0` (criada no passo 2).
3. Em **Release title**, informe:
   `Curator v1.1 — Unified Concurrency, GPU Pipeline Acceleration & Classical ML`
4. Cole o texto da **Seção 4** abaixo na descrição e clique em **Publish release**.

---

## 4. Release Notes (Pronto para Copiar)

```markdown
## What's New in Curator v1.1

### 1. Unified Concurrency Control Plane & Resource Governance
- **Centralized Scheduler & SQLite Task Registry (`SCHEMA_V7`):** Web UI, REST API, CLI, and MCP agents share a single Control Plane with isolated `io`, `cpu`, `gpu`, and `external` worker pools, idempotent task submission, atomic JSON writes, interprocess file locks, and dead-PID recovery.
- **Configurable CPU Workers & Admission Control:** Configurable `cpu_workers` (default `4`, minimum `1`, configurable via `CURATOR_CPU_WORKERS`, REST API, and Settings UI) with thread oversubscription guards (`OMP`/`BLAS`/`n_jobs`), per-tool `ResourceProfile`s (`cpu_cores`, `ram_mb`, `vram_mb`), and GPU/VRAM lease arbitration.
- **MCP + SSE Parity:** `CuratorAI` MCP server routes operations through the local Control Plane when running (with safe standalone fallback) and shares live task state with the Web UI.

### 2. GPU Pipeline Acceleration (4.6× Faster End-to-End) with Automatic CPU Fallback
- **LaMa Watermark Inpainting on GPU (`big-lama.pt` TorchScript CUDA):** Automatic preference for CUDA TorchScript with seamless fallback to `inpainting_lama_2025jan.onnx` on CPU when CUDA or weights are unavailable. Reduced 1,000-image watermark removal from **24.9 min → 3.1 min (8.04× faster)** and cut peak RAM in half (`10.8 GB → 5.3 GB`).
- **Batched GPU WD-v3 ONNX Tagger (`--batch-size 32` + 4 decode threads):** Improved tagging throughput from `5.99 img/s` to **`11.24 img/s` (1.88× faster)** with automatic `CPUExecutionProvider` fallback.
- **Pre-Fly Optimization:** Added 4-thread parallel image decoding and `bfloat16` autocast (with `float16`/CPU fallback), speeding up 1,000-image triage from `3.8 min` to **`2.3 min` (1.68× faster)**.
- **Full 1,000-Image Measured Pipeline (`NVIDIA CMP 170HX`):**
  - With **WD-v3 ONNX**: **`6.9 min`** (`2.43 img/s`, **4.60× faster** than v1.0 baseline)
  - With **RedRocket Hydra 3.5**: **`7.2 min`** (`2.32 img/s`, **4.39× faster** than v1.0 baseline)

### 3. Classical ML & Perceptual Hashing Suite
- Added **Random Forest**, **KNN** (with FAISS GPU-preferred / CPU fallback), **Isolation Forest**, and **pHash/dHash** to the Local Model Catalog, REST API (`/api/classical/*`), `VisionModelRunner`, MCP tools, and standalone CLI scripts (`scripts/models/classical_*.py`, `scripts/models/phash_hasher.py`).
- Added in-memory `joblib` artifact cache with `mtime` invalidation for concurrent predictions.

### 4. Packaging, SQLite Scalability & Windows/Linux Parity
- Reconciled `environment.yml`, `pyproject.toml`, and `requirements.txt` (added `mcp`/`fastmcp`, moved `pytest` to `dev` and `selenium` to `browser` extras, fixed Conda/pip OpenCV & NumPy conflicts).
- Added Windows parity scripts (`repair.bat`, `stop.bat`), hardened `stop.sh` and `mcp.sh`/`mcp.bat` (clean stdio transport), and fixed `FSR/Wine` transactional installation & UI status.
- Added SQLite library indexes (`SCHEMA_V6`), SQL author aggregation with TTL cache, and thumbnail HTTP caching for large datasets.
```
