"""Comprehensive tests for CuratorAI Unified Concurrency Control Plane.

Covers:
  - Atomic JSON writes and interprocess file locks under parallel contention
  - Isolated resource pools (`io`, `cpu`, `gpu`, `external`) so GPU scans never block UI/IO/CPU
  - Task Registry idempotency, cancellation, backpressure, and dead-PID crash recovery
  - GPU/VRAM lease budgeting, exclusive vs shared leases, and abandoned lease expiration
  - FSR/Wine transactional install guard and automatic fallback to `fsr-cas-cpu`
  - REST Control Plane endpoints + concurrent UI/MCP upscale stress
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"
os.environ.setdefault("CURATOR_WORKSPACE", "/tmp/curator_pytest_bootstrap_ws")

from curator.app import create_app
from curator.concurrency import (
    BackpressureError,
    ConcurrencyManager,
    LeaseTimeoutError,
    PRIORITY_BATCH,
    PRIORITY_INTERACTIVE,
    atomic_write_json,
    validate_workspace_path,
)
from curator.config import Settings
from curator.db import Database, now_iso
from curator.events import EventBus
from curator.vision.upscaler import UpscalerService, install_fsr_cli
from curator.workspace import Workspace


def _make_manager(tmp_path: Path, *, pool_limits=None, vram_budget_mb: int = 8192) -> tuple[Workspace, Database, ConcurrencyManager]:
    settings = Settings(tmp_path / "ws")
    ws = Workspace(settings)
    ws.ensure()
    db = Database(settings.db_path)
    bus = EventBus()
    mgr = ConcurrencyManager(ws, db, bus, pool_limits=pool_limits, vram_budget_mb=vram_budget_mb)
    mgr.start()
    return ws, db, mgr


def test_atomic_json_and_workspace_path_guard(tmp_path: Path) -> None:
    ws, _, mgr = _make_manager(tmp_path)
    try:
        target = ws.p("state", "concurrent_state.json")
        errors: list[Exception] = []

        def writer(idx: int) -> None:
            for step in range(10):
                try:
                    atomic_write_json(target, {"writer": idx, "step": step, "items": list(range(50))})
                except Exception as exc:
                    errors.append(exc)

        def reader() -> None:
            for _ in range(30):
                if target.exists():
                    try:
                        data = json.loads(target.read_text(encoding="utf-8"))
                        assert isinstance(data, dict) and "items" in data
                    except Exception as exc:
                        errors.append(exc)
                time.sleep(0.002)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(writer, i) for i in range(6)] + [pool.submit(reader) for _ in range(2)]
            for f in futs:
                f.result()

        assert not errors, f"Concurrent atomic JSON errors: {errors}"
        assert validate_workspace_path(ws, target) == target.resolve()
        with pytest.raises(PermissionError):
            validate_workspace_path(ws, Path("/etc/passwd"))
    finally:
        mgr.stop()


def test_resource_class_isolation_gpu_never_blocks_io_cpu_external(tmp_path: Path) -> None:
    _, _, mgr = _make_manager(tmp_path)
    gpu_started = threading.Event()
    release_gpu = threading.Event()
    try:
        def slow_gpu(tc) -> dict:
            gpu_started.set()
            release_gpu.wait(timeout=5.0)
            tc.check_cancelled()
            return {"gpu": "done"}

        gpu_task, _ = mgr.submit(kind="prefly_sim", resource_class="gpu", fn=slow_gpu, priority=PRIORITY_BATCH)
        assert gpu_started.wait(timeout=2.0)

        t0 = time.perf_counter()
        _, io_res = mgr.run_sync(kind="fsr_dl_sim", resource_class="io", fn=lambda _tc: {"ok": "io"}, timeout=2.0)
        _, cpu_res = mgr.run_sync(kind="cas_sim", resource_class="cpu", fn=lambda _tc: {"ok": "cpu"}, timeout=2.0)
        _, ext_res = mgr.run_sync(kind="wine_sim", resource_class="external", fn=lambda _tc: {"ok": "ext"}, timeout=2.0)
        elapsed = time.perf_counter() - t0

        assert io_res == {"ok": "io"}
        assert cpu_res == {"ok": "cpu"}
        assert ext_res == {"ok": "ext"}
        assert elapsed < 1.5, f"Non-GPU tasks were delayed by GPU task ({elapsed:.2f}s)"
        assert mgr.get_task(gpu_task["id"])["status"] == "running"
    finally:
        release_gpu.set()
        mgr.stop()


def test_task_idempotency_cancellation_and_backpressure(tmp_path: Path) -> None:
    limits = {
        "io": {"workers": 1, "max_queue": 2},
        "cpu": {"workers": 1, "max_queue": 4},
        "external": {"workers": 1, "max_queue": 4},
        "gpu": {"workers": 1, "max_queue": 4},
    }
    _, _, mgr = _make_manager(tmp_path, pool_limits=limits)
    blocker = threading.Event()
    started = threading.Event()
    try:
        def hold(_tc):
            started.set()
            blocker.wait(timeout=5.0)
            return {"held": True}

        t1, dedup1 = mgr.submit(kind="fsr_install", resource_class="io", fn=hold, idempotency_key="fsr_install")
        assert not dedup1
        assert started.wait(timeout=2.0)

        # Idempotent duplicate returns the active task without enqueuing a second copy
        t1_dup, dedup2 = mgr.submit(kind="fsr_install", resource_class="io", fn=hold, idempotency_key="fsr_install")
        assert dedup2 is True
        assert t1_dup["id"] == t1["id"]

        # Queue 2 more tasks to fill max_queue=2, then 3rd triggers BackpressureError
        t2, _ = mgr.submit(kind="q1", resource_class="io", fn=lambda _tc: {"q": 1})
        t3, _ = mgr.submit(kind="q2", resource_class="io", fn=lambda _tc: {"q": 2})
        with pytest.raises(BackpressureError):
            mgr.submit(kind="q3", resource_class="io", fn=lambda _tc: {"q": 3})

        # Cancel queued task t3 before it runs
        cancelled = mgr.cancel(t3["id"])
        assert cancelled is not None and cancelled["status"] == "cancelled"

        blocker.set()
        time.sleep(0.15)
        assert mgr.get_task(t1["id"])["status"] == "completed"
        assert mgr.get_task(t2["id"])["status"] == "completed"
        assert mgr.get_task(t3["id"])["status"] == "cancelled"
    finally:
        blocker.set()
        mgr.stop()


def test_stale_task_and_abandoned_gpu_lease_recovery(tmp_path: Path) -> None:
    ws, db, mgr = _make_manager(tmp_path, vram_budget_mb=6000)
    try:
        now = now_iso()
        # Simulate a dead PID holding a running task and an active GPU lease
        db.execute(
            """
            INSERT INTO tasks(id, kind, resource_class, status, priority, source, actor, progress, stage, payload_json, pid, created_at, started_at, updated_at)
            VALUES ('tsk_dead_1', 'prefly_scan', 'gpu', 'running', 80, 'ui', 'user', 0.5, 'Running', '{}', 999999, ?, ?, ?)
            """,
            (now, now, now),
        )
        db.execute(
            """
            INSERT INTO gpu_leases(lease_id, device, owner_task_id, owner_kind, source, pid, vram_mb, exclusive, priority, status, acquired_at, heartbeat_at, expires_at)
            VALUES ('gpu_dead_1', 'cuda:0', 'tsk_dead_1', 'prefly', 'ui', 999999, 5500, 0, 80, 'active', ?, ?, '2099-01-01T00:00:00+00:00')
            """,
            (now, now),
        )

        rec = mgr.recover_stale_state()
        assert rec["interrupted_tasks"] == 1
        assert rec["expired_leases"] == 1
        assert mgr.get_task("tsk_dead_1")["status"] == "interrupted"
        assert mgr.gpu.list_leases(active_only=True) == []
    finally:
        mgr.stop()


def test_gpu_vram_budget_and_exclusive_leases(tmp_path: Path) -> None:
    _, _, mgr = _make_manager(tmp_path, vram_budget_mb=6000)
    try:
        l1 = mgr.gpu.acquire(owner_kind="siglip", vram_mb=3000, device="cuda:0", priority=PRIORITY_INTERACTIVE)
        l2 = mgr.gpu.acquire(owner_kind="dinov2", vram_mb=3000, device="cuda:0", priority=PRIORITY_INTERACTIVE)
        assert l2["used_mb"] == 6000

        # Exceeding 6000 MB budget must time out
        with pytest.raises(LeaseTimeoutError):
            mgr.gpu.acquire(owner_kind="yolo", vram_mb=1024, device="cuda:0", timeout_sec=0.15)

        mgr.gpu.release(l1["lease_id"])
        mgr.gpu.release(l2["lease_id"])

        # Exclusive lease blocks shared leases until released
        with mgr.gpu.lease(owner_kind="trainer", vram_mb=4096, exclusive=True, device="cuda:0"):
            with pytest.raises(LeaseTimeoutError):
                mgr.gpu.acquire(owner_kind="reader", vram_mb=512, device="cuda:0", timeout_sec=0.15)
    finally:
        mgr.stop()


def test_fsr_fallback_to_cpu_and_transactional_install_guard(tmp_path: Path) -> None:
    ws, _, mgr = _make_manager(tmp_path)
    try:
        src = ws.p("sandbox", "in.png")
        src.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), color=(80, 120, 200)).save(src, format="PNG")

        upscaler = UpscalerService(ws)
        res = upscaler.upscale_image(src, engine="fsr-1.0", scale=2.0, fallback_to_cpu=True)
        assert res["ok"] is True
        assert res["engine"] == "fsr-cas-cpu"
        assert res["fallback_used"] is True
        assert res["requested_engine"] == "fsr-1.0"
        assert Path(res["output_path"]).is_file()

        # Transactional install guard: bad URL/non-zip must not leave corrupted files behind
        with pytest.raises(Exception):
            install_fsr_cli(ws, url="http://127.0.0.1:1/nonexistent.zip")
        leftovers = list(ws.p("tools", "sd-webui-fsr-integration-for-neo").glob("*.tmp"))
        assert leftovers == []
    finally:
        mgr.stop()


def test_rest_control_plane_endpoints_and_concurrent_ui_mcp_upscale(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx
    src = ctx.ws.p("sandbox", "sample.png")
    src.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(150, 90, 40)).save(src, format="PNG")

    with TestClient(app) as client:
        st = client.get("/api/concurrency/status")
        assert st.status_code == 200
        body = st.json()
        assert body["ok"] is True
        assert set(body["pools"].keys()) == {"io", "cpu", "gpu", "external"}

        # Fire concurrent upscale requests simulating UI and MCP agents simultaneously
        def call_upscale(source_hdr: str) -> dict:
            r = client.post(
                "/api/upscale",
                json={"path": str(src), "engine": "fsr-cas-cpu", "scale": 2.0},
                headers={"X-Curator-Source": source_hdr},
            )
            assert r.status_code == 200
            return r.json()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(call_upscale, ["ui", "mcp", "ui", "mcp"]))

        assert len(results) == 4
        assert all(r["ok"] and r["new_size"] == [128, 128] for r in results)

        tasks_resp = client.get("/api/tasks?kind=upscale_image&limit=10")
        assert tasks_resp.status_code == 200
        items = tasks_resp.json()["items"]
        assert len(items) >= 4
        sources = {it["source"] for it in items}
        assert {"ui", "mcp"}.issubset(sources)

        leases_resp = client.get("/api/gpu/leases")
        assert leases_resp.status_code == 200
        assert "leases" in leases_resp.json()
