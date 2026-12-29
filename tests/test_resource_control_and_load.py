"""Integration tests for configurable CPU workers, Resource Profiles, GPU-preferred fallback, joblib cache, and real CPU/GPU loads."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"
os.environ.setdefault("CURATOR_WORKSPACE", "/tmp/curator_pytest_bootstrap_ws")

from curator.app import create_app
from curator.concurrency import (
    PRIORITY_INTERACTIVE,
    ResourceBudgetError,
    ResourceProfile,
    TaskCancelledError,
)
from curator.config import ROOT


def _make_dataset(base: Path, per_class: int = 18) -> tuple[Path, list[str]]:
    paths: list[str] = []
    for idx, cls in enumerate(("art", "photo")):
        d = base / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            p = d / f"{cls}_{i:02d}.png"
            im = Image.new("RGB", (96 + idx * 32, 96), color=(200 - idx * 140, 60 + i * 3, 50 + idx * 150))
            ImageDraw.Draw(im).rectangle([12, 12, 70, 70], outline=(255, 255, 255), width=2)
            im.save(p, format="PNG")
            paths.append(str(p))
    return base, paths


def test_configurable_cpu_workers_persistence_and_observability(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        # Default CPU workers = 4
        cfg = client.get("/api/concurrency/config").json()
        assert cfg["cpu_workers"] == 4
        assert cfg["effective_internal_threads"] >= 1
        assert cfg["gpu_preferred"] is True

        # Reconfigure dynamically to 2, then to 6 (clamped >= 1)
        u1 = client.patch("/api/concurrency/config", json={"cpu_workers": 2, "ram_reserve_mb": 256})
        assert u1.status_code == 200
        assert u1.json()["cpu_workers"] == 2
        assert u1.json()["ram_reserve_mb"] == 256

        st = client.get("/api/concurrency/status").json()
        assert st["pools"]["cpu"]["workers"] == 2
        assert st["cpu"]["logical_cores"] >= 1
        assert st["ram"]["total_mb"] > 0
        assert "cuda:0" in st["gpu"]["by_device"]
        assert "waiting_for_resources" in st
        assert "resource_profiles" in st

        # Persists across a fresh app instance on the same workspace
        app2 = create_app(tmp_path / "ws")
        assert app2.state.ctx.concurrency.get_config()["cpu_workers"] == 2


def test_joblib_cache_invalidation_and_gpu_preferred_fallback(tmp_path: Path) -> None:
    ds_dir, all_paths = _make_dataset(tmp_path / "ds", per_class=18)  # 36 images (>= min_items_for_gpu=32)
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx

    with TestClient(app) as client:
        assert client.post("/api/classical/random-forest/train", json={"dataset_dir": str(ds_dir), "n_estimators": 30}).status_code == 200
        assert client.post("/api/classical/knn/train", json={"dataset_dir": str(ds_dir), "n_neighbors": 3}).status_code == 200

        # 1. Cache miss -> cache hit -> retrain -> cache miss (invalidation)
        p1 = client.post("/api/classical/random-forest/predict", json={"paths": all_paths[:4]}).json()
        p2 = client.post("/api/classical/random-forest/predict", json={"paths": all_paths[:4]}).json()
        assert p1["cache_hit"] is False
        assert p2["cache_hit"] is True
        # RF falls back to CPU because cuML is not installed (vram_reserved_mb == 0)
        assert p1["backend"]["backend_used"] == "cpu"
        assert p1["backend"]["vram_reserved_mb"] == 0

        # Retrain invalidates cache
        assert client.post("/api/classical/random-forest/train", json={"dataset_dir": str(ds_dir), "n_estimators": 35}).status_code == 200
        p3 = client.post("/api/classical/random-forest/predict", json={"paths": all_paths[:4]}).json()
        assert p3["cache_hit"] is False

        # 2. KNN GPU-preferred policy + automatic CPU fallback when GPU is busy
        import torch

        has_cuda = bool(torch.cuda.is_available())
        k_auto = client.post("/api/classical/knn/predict", json={"paths": all_paths}).json()
        assert k_auto["ok"] is True
        if has_cuda:
            assert k_auto["backend"]["backend_used"] == "gpu"
            assert k_auto["backend"]["fallback_used"] is False
            assert k_auto["backend"]["vram_reserved_mb"] > 0

            # Hold an exclusive GPU lease -> KNN must automatically fall back to CPU without failing!
            with ctx.concurrency.gpu.lease(owner_kind="test_busy_gpu", vram_mb=2048, exclusive=True, device="cuda:0"):
                k_fb = client.post("/api/classical/knn/predict", json={"paths": all_paths}).json()
                assert k_fb["ok"] is True
                assert k_fb["backend"]["backend_used"] == "cpu"
                assert k_fb["backend"]["fallback_used"] is True
                assert k_fb["backend"]["vram_reserved_mb"] == 0
                assert "busy" in k_fb["backend"]["fallback_reason"].lower()
        else:
            assert k_auto["backend"]["backend_used"] == "cpu"
            assert k_auto["backend"]["fallback_used"] is True

        # 3. pHash always runs on CPU (cost-aware, 0 VRAM)
        ph = client.post("/api/classical/phash", json={"paths": all_paths[:6]}).json()
        assert ph["backend"]["backend_used"] == "cpu"
        assert ph["backend"]["vram_reserved_mb"] == 0


def test_real_cpu_ram_gpu_load_admission_and_cancellation_release(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx

    with TestClient(app) as client:
        # 1. Impossible RAM request is rejected by admission control without deadlock or leak
        huge_prof = ResourceProfile(cpu_cores=1, ram_mb=99_999_999, vram_mb=0)
        with pytest.raises(ResourceBudgetError):
            ctx.concurrency.run_sync(
                kind="impossible_ram",
                resource_class="cpu",
                fn=lambda _tc: {"never": True},
                profile=huge_prof,
                timeout=5.0,
            )
        st_after_err = client.get("/api/concurrency/status").json()
        assert st_after_err["ram"]["reserved_mb"] == 0
        assert st_after_err["cpu"]["reserved_cores"] == 0

        # 2. Cancellation during execution releases reserved CPU/RAM cleanly
        started = threading.Event()
        def cancellable_cpu(tc):
            started.set()
            for _ in range(50):
                tc.check_cancelled()
                time.sleep(0.02)
            return {"ok": True}

        t_info, _ = ctx.concurrency.submit(
            kind="cancel_load",
            resource_class="cpu",
            fn=cancellable_cpu,
            priority=PRIORITY_INTERACTIVE,
            profile=ResourceProfile(cpu_cores=1, ram_mb=128),
        )
        assert started.wait(timeout=2.0)
        ctx.concurrency.cancel(t_info["id"])
        time.sleep(0.15)
        assert ctx.concurrency.get_task(t_info["id"])["status"] == "cancelled"
        st_after_cancel = client.get("/api/concurrency/status").json()
        assert st_after_cancel["ram"]["reserved_mb"] == 0
        assert st_after_cancel["cpu"]["reserved_cores"] == 0

        # 3. Real CPU + RAM + GPU (if CUDA available) mixed load via scripts/simulate_load.py
        import torch

        mode = "mixed" if torch.cuda.is_available() else "cpu"
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "simulate_load.py"),
                "--mode", mode,
                "--duration", "0.3",
                "--ram-mb", "32",
                "--vram-mb", "128",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        sim_out = json.loads(proc.stdout)
        if mode == "mixed":
            assert sim_out["cpu"]["ok"] is True
            assert sim_out["ram"]["ok"] is True
            assert sim_out["gpu"]["ok"] is True
            assert sim_out["gpu"]["vram_delta_mb"] >= 100.0
            assert sim_out["gpu"]["matmul_ops"] > 0
        else:
            assert sim_out["ok"] is True
