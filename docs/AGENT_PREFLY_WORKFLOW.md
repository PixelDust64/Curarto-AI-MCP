# Automated Agent Workflow: VLM Pre-Processing & Pre-Fly Classifier Training

> **Audience:** Autonomous agents or CI scripts interacting with `curator` for the first time via its REST API.  
> **Base URL:** `http://127.0.0.1:7870` (or LAN `http://172.26.202.144:7870`)  
> **API Reference:** [API_USAGE_GUIDE.md](file:///home/lsd/Projetos/curator/docs/API_USAGE_GUIDE.md)

---

## Step 1 — Verify Server Health & Discover Configured VLM Providers

Check that the server is reachable and inspect configured local/external VLM providers:

```bash
curl -s http://127.0.0.1:7870/api/health
curl -s http://127.0.0.1:7870/api/providers
```

Pick an enabled provider with `"vision"` capability (e.g. `inkling-2-mini-uncensored` at `http://172.26.202.144:1234/v1`) and verify live connectivity:

```bash
PROVIDER_ID="<provider_id_from_list>"
curl -s -X POST "http://127.0.0.1:7870/api/providers/${PROVIDER_ID}/test"
```

Confirm `"test": {"ok": true, ...}` before proceeding. If no provider is configured, register one with `POST /api/providers` first.

---

## Step 2 — Inspect Training Dataset State

Check available category folders and image counts in `workspace/sandbox/prefly_by_category/`:

```bash
curl -s http://127.0.0.1:7870/api/prefly/lab/status
```

---

## Step 3 — Run Multi-Label Ranked-Preference VLM Pre-Processing

Launch the 2-pass local VLM pre-processor:
- **Pass 1:** Generates natural-language `.txt` descriptions alongside each image for future human review (not used in automated scoring).
- **Pass 2:** Generates a ranked-preference `.json` sidecar (`ranked_categories` ordered from most to least fitting, e.g., `photos_animals` first for a dog photo) and builds `multilabel_manifest.json` using `secondary_threshold` (`0.55`).

```bash
curl -s -X POST http://127.0.0.1:7870/api/prefly/lab/analyze \
  -H "Content-Type: application/json" \
  -d "{
    \"provider_id\": \"${PROVIDER_ID}\",
    \"overwrite\": false,
    \"max_images\": 0,
    \"secondary_threshold\": 0.55,
    \"concurrency\": 2
  }"
```

Poll `GET /api/prefly/lab/status` every 5–10 seconds until `vlm.status` transitions from `"running"` to `"completed"` (or use `POST /api/prefly/lab/analyze/stop` to abort cleanly).

---

## Step 4 — Train & Tune Both Classification Models (`SigLIP-384` + `DINOv2-Large`)

Once VLM pre-processing completes, train both noise-separation backbones in `multilabel` mode (Sigmoid + `BCEWithLogitsLoss` + 50/50 out-of-sample per-class F1 threshold tuning) using `multilabel_manifest.json`:

```bash
curl -s -X POST http://127.0.0.1:7870/api/prefly/lab/train \
  -H "Content-Type: application/json" \
  -d '{
    "models": ["siglip384", "dinov2_large"],
    "mode": "multilabel",
    "epochs": 200,
    "dropout": 0.35,
    "use_vlm_multilabel": true,
    "batch_size": 128
  }'
```

Poll `GET /api/prefly/lab/status` until `train.status == "completed"` (or call `POST /api/prefly/lab/train/stop` to abort cleanly). Inspect `training_report` (`top1_accuracy_pct`, `macro_f1_pct`, `slop_caught_pct`, `art_kept_pct`, and per-class `f1` & `threshold`).

---

## Step 5 — Optional: Run Live Pre-Fly Inference on the Library

With the newly trained checkpoints saved in `workspace/models/classification/prefly/`, run inference on active Library assets (`batch_size` defaults to `64` and can be persisted via `PATCH /api/settings` `{"prefly": {"batch_size": 128}}`):

```bash
curl -s -X POST http://127.0.0.1:7870/api/prefly/run \
  -H "Content-Type: application/json" \
  -d '{"models": ["siglip384", "dinov2_large"], "batch_size": 128}'
```
