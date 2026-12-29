"""Unit & concurrency tests for Random Forest, KNN, Isolation Forest, and pHash endpoints & scripts."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"
os.environ.setdefault("CURATOR_WORKSPACE", "/tmp/curator_pytest_bootstrap_ws")

from curator.app import create_app
from curator.concurrency import PRIORITY_BATCH
from curator.config import ROOT


def _build_synthetic_dataset(base: Path) -> tuple[Path, list[Path]]:
    art_dir = base / "art"
    photo_dir = base / "photo"
    art_dir.mkdir(parents=True, exist_ok=True)
    photo_dir.mkdir(parents=True, exist_ok=True)

    sample_files: list[Path] = []
    for i in range(6):
        p = art_dir / f"art_{i}.png"
        im = Image.new("RGB", (128, 128), color=(220, 40 + i * 5, 40))
        d = ImageDraw.Draw(im)
        d.rectangle([20, 20, 100, 100], outline=(255, 255, 255), width=3)
        im.save(p, format="PNG")
        sample_files.append(p)

    for i in range(6):
        p = photo_dir / f"photo_{i}.jpg"
        im = Image.new("RGB", (64, 96), color=(20, 60 + i * 5, 200))
        d = ImageDraw.Draw(im)
        d.ellipse([10, 15, 50, 75], fill=(40, 180, 90))
        im.save(p, format="JPEG", quality=85)
        sample_files.append(p)

    # Exact near-duplicate of art_0 for pHash clustering test
    dup = art_dir / "art_0_dup.png"
    Image.open(art_dir / "art_0.png").save(dup, format="PNG")
    sample_files.append(dup)
    return base, sample_files


def test_classical_endpoints_train_predict_and_concurrency_with_gpu_busy(tmp_path: Path) -> None:
    ds_dir, samples = _build_synthetic_dataset(tmp_path / "dataset")
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx

    with TestClient(app) as client:
        # 1. Status before training
        st0 = client.get("/api/classical/status").json()
        assert st0["ok"] is True
        assert st0["models"]["phash-perceptual-hash"]["ready"] is True
        assert st0["models"]["random-forest-classifier"]["ready"] is False

        # 2. Train RF, KNN, and Isolation Forest via REST API
        r_rf = client.post("/api/classical/random-forest/train", json={"dataset_dir": str(ds_dir), "n_estimators": 40})
        assert r_rf.status_code == 200, r_rf.text
        assert r_rf.json()["ok"] is True
        assert set(r_rf.json()["classes"]) == {"art", "photo"}

        r_knn = client.post("/api/classical/knn/train", json={"dataset_dir": str(ds_dir), "n_neighbors": 3})
        assert r_knn.status_code == 200, r_knn.text
        assert r_knn.json()["ok"] is True

        r_if = client.post(
            "/api/classical/isolation-forest/train",
            json={"dataset_dir": str(ds_dir), "contamination": 0.1, "n_estimators": 40},
        )
        assert r_if.status_code == 200, r_if.text
        assert r_if.json()["ok"] is True

        st1 = client.get("/api/classical/status").json()
        for mid in ("random-forest-classifier", "knn-embedding-classifier", "isolation-forest-anomaly", "phash-perceptual-hash"):
            assert st1["models"][mid]["ready"] is True

        # 3. Concurrency test: block GPU pool while UI & MCP hit all 4 classical endpoints simultaneously
        gpu_started = threading.Event()
        gpu_release = threading.Event()

        def hold_gpu(_tc):
            gpu_started.set()
            gpu_release.wait(timeout=10.0)
            return {"gpu": "done"}

        ctx.concurrency.submit(kind="prefly_sim", resource_class="gpu", fn=hold_gpu, priority=PRIORITY_BATCH)
        assert gpu_started.wait(timeout=2.0)

        test_paths = [str(ds_dir / "art" / "art_0.png"), str(ds_dir / "art" / "art_0_dup.png"), str(ds_dir / "photo" / "photo_0.jpg")]
        try:
            def call_rf():
                r = client.post("/api/classical/random-forest/predict", json={"paths": test_paths}, headers={"X-Curator-Source": "ui"})
                assert r.status_code == 200
                return r.json()

            def call_knn():
                r = client.post("/api/classical/knn/predict", json={"paths": test_paths}, headers={"X-Curator-Source": "mcp"})
                assert r.status_code == 200
                return r.json()

            def call_if():
                r = client.post("/api/classical/isolation-forest/predict", json={"paths": test_paths}, headers={"X-Curator-Source": "ui"})
                assert r.status_code == 200
                return r.json()

            def call_phash():
                r = client.post("/api/classical/phash", json={"paths": test_paths, "hamming_threshold": 4}, headers={"X-Curator-Source": "mcp"})
                assert r.status_code == 200
                return r.json()

            with ThreadPoolExecutor(max_workers=4) as pool:
                f_rf = pool.submit(call_rf)
                f_knn = pool.submit(call_knn)
                f_if = pool.submit(call_if)
                f_ph = pool.submit(call_phash)
                res_rf, res_knn, res_if, res_ph = f_rf.result(), f_knn.result(), f_if.result(), f_ph.result()

            assert res_rf["items"][0]["predicted_category"] == "art"
            assert res_rf["items"][2]["predicted_category"] == "photo"
            assert res_knn["items"][0]["predicted_category"] == "art"
            assert res_knn["items"][2]["predicted_category"] == "photo"
            assert res_if["count"] == 3
            assert len(res_ph["duplicate_clusters"]) == 1
        finally:
            gpu_release.set()

        # Verify tasks were tracked in Control Plane across both ui and mcp sources
        tasks = client.get("/api/tasks?resource_class=cpu&limit=20").json()["items"]
        kinds = {t["kind"] for t in tasks}
        assert {"classical_rf_predict", "classical_knn_predict", "classical_iforest_predict", "classical_phash"}.issubset(kinds)


def test_callable_model_runner_and_sequence_script(tmp_path: Path) -> None:
    ds_dir, _ = _build_synthetic_dataset(tmp_path / "dataset")
    ws_dir = tmp_path / "ws_seq"

    # 1. End-to-end sequence script (pHash -> IForest -> RF -> KNN)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_classical_ml_sequence.py"),
            "--dataset-dir",
            str(ds_dir),
            "--workspace",
            str(ws_dir),
            "--n-estimators",
            "30",
            "--n-neighbors",
            "3",
            "--json",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    seq = json.loads(proc.stdout)
    assert seq["ok"] is True
    assert seq["steps"]["1_phash"]["count"] > 0
    assert seq["steps"]["3_random_forest"]["train"]["ok"] is True
    assert seq["steps"]["4_knn"]["train"]["ok"] is True

    # 2. Verify all 4 scripts are callable via VisionModelRunner
    app = create_app(ws_dir)
    runner = app.state.ctx.model_runner
    sample_img = str(ds_dir / "art" / "art_0.png")
    for mid in ("random-forest-classifier", "knn-embedding-classifier", "isolation-forest-anomaly", "phash-perceptual-hash"):
        out = runner.invoke(mid, path=sample_img, device="cpu", extra_args=["--workspace", str(ws_dir)])
        assert out["ok"] is True, f"{mid} failed: {out}"
        assert isinstance(out["results"], list) and len(out["results"]) == 1
