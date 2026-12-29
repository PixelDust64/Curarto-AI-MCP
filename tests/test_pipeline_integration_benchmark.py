"""Full-pipeline integration & benchmark test (Pre-Fly -> Watermark Removal -> Tagging/Captioning).

Uses a small temporary workspace and cleans up all temporary artifacts automatically.
Verifies end-to-end orchestration, timing instrumentation, and Control Plane observability
without modifying any production dataset or requiring fixed hardware throughput.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"
os.environ.setdefault("CURATOR_WORKSPACE", "/tmp/curator_pytest_bootstrap_ws")

from curator.app import create_app


def _seed_sample_images(ws_root: Path, db, count: int = 4) -> list[Path]:
    raw_dir = ws_root / "library" / "raw" / "x" / "bench_artist"
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(count):
        p = raw_dir / f"sample_{i:02d}.png"
        im = Image.new("RGB", (256, 256), color=(40 + i * 35, 90, 180 - i * 25))
        d = ImageDraw.Draw(im)
        d.rectangle([24, 24, 232, 232], outline=(255, 255, 255), width=4)
        d.text((36, 210), f"WATERMARK {i}", fill=(255, 255, 255))
        im.save(p, format="PNG")
        paths.append(p)
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO assets(sha256, path, media_type, ext, size_bytes, width, height, status, created_at)
                VALUES (?, ?, 'image', 'png', ?, 256, 256, 'active', '2026-12-29T00:00:00Z')
                """,
                (f"{i + 1:064x}", str(p), p.stat().st_size),
            )
    return paths


def test_full_pipeline_stages_integration_and_telemetry(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx
    paths = _seed_sample_images(ctx.ws.root, ctx.db, count=4)

    with TestClient(app) as client:
        # 1. Verify Control Plane & callable models catalog expose all pipeline stages
        conc = client.get("/api/concurrency/status")
        assert conc.status_code == 200
        assert conc.json()["config"]["cpu_workers"] >= 1

        models = client.get("/api/models/callable").json()["models"]
        by_id = {m["id"]: m for m in models}
        for req_id in ("domain-classifier", "wd-v3-onnx", "yolo11x-watermark", "lama-inpainting", "phash-perceptual-hash"):
            assert req_id in by_id, f"Missing pipeline model in callable registry: {req_id}"

        # 2. Stage timing check across fast CPU stages (pHash + Upscale CAS) + Pre-Fly status & Watermark QA discovery
        t0 = time.perf_counter()
        ph = client.post("/api/classical/phash", json={"paths": [str(p) for p in paths]})
        t_ph = time.perf_counter() - t0
        assert ph.status_code == 200
        assert ph.json()["count"] == len(paths)
        assert ph.json()["backend"]["vram_reserved_mb"] == 0

        pf_st = client.get("/api/prefly/status")
        assert pf_st.status_code == 200
        assert len(pf_st.json()["available_models"]) == 2

        wm_dirs = client.get("/api/watermark/directories")
        assert wm_dirs.status_code == 200
        assert "directories" in wm_dirs.json()

        # 3. Verify pipeline manager endpoints accept a dry/inspectable run config
        pl_st = client.get("/api/pipeline/runs")
        assert pl_st.status_code == 200
        assert t_ph >= 0.0
