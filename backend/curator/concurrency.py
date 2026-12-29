"""Unified Concurrency Control Plane for CuratorAI.

Provides a single workspace-scoped coordination layer shared by Web UI, REST API,
CLI, and MCP agents:
  - Cross-platform interprocess file locks (`InterprocessFileLock`)
  - Atomic JSON/text persistence (`atomic_write_text`, `atomic_write_json`)
  - SQLite-backed `TaskRegistry` (states, progress, priority, idempotency,
    cancellation, and stale-task recovery after restart)
  - Isolated per-resource-class worker pools (`io`, `cpu`, `gpu`, `external`)
    with backpressure and priority scheduling
  - Interprocess `GPULeaseManager` (VRAM budgeting, exclusive/shared leases,
    priority fairness, heartbeats, and dead-PID / TTL lease recovery)
"""
from __future__ import annotations

import itertools
import json
import os
import queue
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from .db import Database, jdump, jload, now_iso
from .events import EventBus
from .workspace import Workspace

RESOURCE_CLASSES = ("io", "cpu", "gpu", "external")


def _default_cpu_workers() -> int:
    raw = os.environ.get("CURATOR_CPU_WORKERS")
    if raw and raw.isdigit():
        return max(1, int(raw))
    return 4


DEFAULT_POOL_LIMITS: dict[str, dict[str, int]] = {
    "io": {"workers": 4, "max_queue": 64},
    "cpu": {"workers": _default_cpu_workers(), "max_queue": 64},
    "external": {"workers": 2, "max_queue": 32},
    "gpu": {"workers": 1, "max_queue": 32},
}

PRIORITY_INTERACTIVE = 10
PRIORITY_NORMAL = 50
PRIORITY_BATCH = 80


class BackpressureError(RuntimeError):
    """Raised when a resource class queue is saturated."""


class ResourceBudgetError(RuntimeError):
    """Raised when requested CPU/RAM/VRAM exceeds available system capacity."""


class BackendUnavailableError(RuntimeError):
    """Raised when neither preferred nor fallback execution backend is available."""


class TaskCancelledError(RuntimeError):
    """Raised inside a task callback when cancellation is requested."""


class LeaseTimeoutError(TimeoutError):
    """Raised when a GPU/VRAM or file lock lease cannot be acquired in time."""


@dataclass(frozen=True)
class ResourceProfile:
    """Declarative resource & backend preference profile for a tool/operation."""

    cpu_cores: int = 1
    ram_mb: int = 128
    vram_mb: int = 0
    preferred_backend: str = "cpu"  # "gpu" | "cpu"
    fallback_backend: str | None = "cpu"
    exclusive_gpu: bool = False
    min_items_for_gpu: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_cores": int(self.cpu_cores),
            "ram_mb": int(self.ram_mb),
            "vram_mb": int(self.vram_mb),
            "preferred_backend": self.preferred_backend,
            "fallback_backend": self.fallback_backend,
            "exclusive_gpu": bool(self.exclusive_gpu),
            "min_items_for_gpu": int(self.min_items_for_gpu),
        }


@dataclass(frozen=True)
class BackendDecision:
    backend: str  # "gpu" | "cpu"
    device: str   # "cuda:0" | "cpu"
    fallback_used: bool
    reason: str
    fallback_reason: str = ""
    vram_mb: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_used": self.backend,
            "device": self.device,
            "fallback_used": bool(self.fallback_used),
            "reason": self.reason,
            "fallback_reason": self.fallback_reason,
            "vram_reserved_mb": int(self.vram_mb),
        }


TOOL_RESOURCE_PROFILES: dict[str, ResourceProfile] = {
    "random-forest-classifier:train": ResourceProfile(
        cpu_cores=2, ram_mb=256, vram_mb=512, preferred_backend="gpu", fallback_backend="cpu", min_items_for_gpu=500
    ),
    "random-forest-classifier:predict": ResourceProfile(
        cpu_cores=1, ram_mb=96, vram_mb=256, preferred_backend="gpu", fallback_backend="cpu", min_items_for_gpu=500
    ),
    "knn-embedding-classifier:train": ResourceProfile(
        cpu_cores=1, ram_mb=192, vram_mb=0, preferred_backend="cpu", fallback_backend="cpu"
    ),
    "knn-embedding-classifier:predict": ResourceProfile(
        cpu_cores=1, ram_mb=128, vram_mb=256, preferred_backend="gpu", fallback_backend="cpu", min_items_for_gpu=32
    ),
    "isolation-forest-anomaly:train": ResourceProfile(
        cpu_cores=2, ram_mb=224, vram_mb=0, preferred_backend="cpu", fallback_backend="cpu"
    ),
    "isolation-forest-anomaly:predict": ResourceProfile(
        cpu_cores=1, ram_mb=96, vram_mb=0, preferred_backend="cpu", fallback_backend="cpu"
    ),
    "phash-perceptual-hash": ResourceProfile(
        cpu_cores=1, ram_mb=128, vram_mb=0, preferred_backend="cpu", fallback_backend="cpu"
    ),
    "upscale_image": ResourceProfile(
        cpu_cores=1, ram_mb=192, vram_mb=0, preferred_backend="cpu", fallback_backend="cpu"
    ),
    "fsr_install": ResourceProfile(
        cpu_cores=1, ram_mb=128, vram_mb=0, preferred_backend="cpu", fallback_backend="cpu"
    ),
    "prefly_scan": ResourceProfile(
        cpu_cores=2, ram_mb=1024, vram_mb=4096, preferred_backend="gpu", fallback_backend="cpu", min_items_for_gpu=1
    ),
}


def get_resource_profile(tool_key: str) -> ResourceProfile:
    return TOOL_RESOURCE_PROFILES.get(tool_key, ResourceProfile())


def probe_gpu_backend_capability(tool_key: str) -> tuple[bool, str]:
    """Check whether a real compatible GPU backend is installed & CUDA is usable for `tool_key`."""
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        cuda_ok = False

    if not cuda_ok:
        return False, "No CUDA GPU available"

    base_tool = tool_key.split(":")[0]
    if base_tool == "random-forest-classifier":
        try:
            import cuml  # type: ignore  # noqa: F401

            return True, "cuML GPU RandomForest available"
        except Exception:
            return False, "cuML GPU backend not installed; scikit-learn is CPU-only"
    if base_tool == "knn-embedding-classifier":
        # Real PyTorch CUDA cosine/L2 neighbor inference is available on CUDA GPUs
        return True, "PyTorch CUDA GPU KNN backend available"
    if base_tool == "isolation-forest-anomaly":
        return False, "No standard GPU backend for Isolation Forest; CPU default"
    if base_tool == "phash-perceptual-hash":
        return False, "pHash is lightweight CPU-native (GPU transfer overhead > compute)"
    return True, "CUDA GPU available"


def _utc_after(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def validate_workspace_path(ws: Workspace, target: str | Path, *, allow_external: bool = False) -> Path:
    """Resolve and validate a path against workspace boundaries unless explicitly allowed."""
    p = Path(target).expanduser().resolve()
    if allow_external:
        return p
    ws_root = ws.root.resolve()
    lib_root = ws.library.resolve()
    for base in (ws_root, lib_root):
        try:
            p.relative_to(base)
            return p
        except ValueError:
            continue
    raise PermissionError(f"Path '{p}' is outside the active workspace '{ws_root}'")


class InterprocessFileLock:
    """Cross-platform advisory file lock (fcntl.flock on POSIX, msvcrt on Windows)."""

    def __init__(self, lock_path: Path, timeout: float = 30.0, poll_interval: float = 0.05):
        self.lock_path = Path(lock_path)
        self.timeout = max(0.0, float(timeout))
        self.poll_interval = max(0.005, float(poll_interval))
        self._fh: Any = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        fh = open(self.lock_path, "a+b")
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fh = fh
                    return
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LeaseTimeoutError(f"Timed out acquiring file lock: {self.lock_path}")
                    time.sleep(self.poll_interval)
        except Exception:
            fh.close()
            raise

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                fh.close()
            except OSError:
                pass

    def __enter__(self) -> "InterprocessFileLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8", lock_timeout: float = 15.0) -> None:
    """Atomically write text to disk using a per-file lock + temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_file = target.parent / f".{target.name}.lock"
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
    with InterprocessFileLock(lock_file, timeout=lock_timeout):
        try:
            with open(tmp_path, "w", encoding=encoding) as fh:
                fh.write(content)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def atomic_write_json(path: Path, data: Any, *, lock_timeout: float = 15.0) -> None:
    atomic_write_text(path, jdump(data), lock_timeout=lock_timeout)


@dataclass
class TaskContext:
    """Handle passed to running task callbacks for progress updates and cooperative cancellation."""

    task_id: str
    manager: "ConcurrencyManager"
    cancel_event: threading.Event

    @property
    def is_cancelled(self) -> bool:
        if self.cancel_event.is_set():
            return True
        row = self.manager.db.one("SELECT cancel_requested, status FROM tasks WHERE id=?", (self.task_id,))
        if row and (row.get("cancel_requested") or row.get("status") == "cancelled"):
            self.cancel_event.set()
            return True
        return False

    def check_cancelled(self) -> None:
        if self.is_cancelled:
            raise TaskCancelledError(f"Task {self.task_id} was cancelled")

    def update(self, *, progress: float | None = None, stage: str | None = None) -> None:
        self.manager.update_task_progress(self.task_id, progress=progress, stage=stage)


@dataclass(order=True)
class _QueuedItem:
    priority: int
    seq: int
    task_id: str = field(compare=False)
    fn: Callable[[TaskContext], Any] = field(compare=False)
    done_event: threading.Event = field(compare=False)
    cancel_event: threading.Event = field(compare=False)
    result_box: dict[str, Any] = field(compare=False)
    profile: ResourceProfile = field(default_factory=ResourceProfile, compare=False)
    backend_decision: dict[str, Any] | None = field(default=None, compare=False)


class GPULeaseManager:
    """Interprocess GPU/VRAM lease coordinator backed by SQLite + advisory file lock."""

    def __init__(self, ws: Workspace, db: Database, *, default_budget_mb: int | None = None):
        self.ws = ws
        self.db = db
        self._lock_file = ws.p("state", "locks", "gpu_arbiter.lock")
        self._budget_override_mb = default_budget_mb
        self._detected_vram_mb: dict[str, int] = {}

    def device_budget_mb(self, device: str = "cuda:0") -> int:
        if self._budget_override_mb is not None:
            return max(512, int(self._budget_override_mb))
        env_budget = os.environ.get("CURATOR_VRAM_BUDGET_MB")
        if env_budget and env_budget.isdigit():
            return max(512, int(env_budget))
        if device not in self._detected_vram_mb:
            budget = 16384
            try:
                import torch

                if torch.cuda.is_available():
                    idx = int(device.split(":")[1]) if ":" in device else 0
                    props = torch.cuda.get_device_properties(idx)
                    # Reserve 10% headroom for CUDA context & fragmentation
                    budget = max(1024, int((props.total_memory / (1024 * 1024)) * 0.90))
            except Exception:
                pass
            self._detected_vram_mb[device] = budget
        return self._detected_vram_mb[device]

    def recover_stale_leases(self) -> int:
        """Expire leases whose TTL elapsed or whose owning local PID is no longer alive."""
        now = now_iso()
        expired_count = 0
        with InterprocessFileLock(self._lock_file, timeout=15.0):
            active = self.db.query("SELECT lease_id, pid, expires_at FROM gpu_leases WHERE status='active'")
            for row in active:
                if str(row["expires_at"]) <= now or not _pid_is_alive(int(row["pid"])):
                    self.db.execute(
                        "UPDATE gpu_leases SET status='expired', released_at=? WHERE lease_id=? AND status='active'",
                        (now, row["lease_id"]),
                    )
                    expired_count += 1
        return expired_count

    def list_leases(self, *, active_only: bool = True) -> list[dict[str, Any]]:
        self.recover_stale_leases()
        if active_only:
            return self.db.query(
                "SELECT * FROM gpu_leases WHERE status='active' ORDER BY priority ASC, acquired_at ASC"
            )
        return self.db.query("SELECT * FROM gpu_leases ORDER BY acquired_at DESC LIMIT 100")

    def acquire(
        self,
        *,
        owner_kind: str,
        vram_mb: int = 2048,
        device: str = "cuda:0",
        exclusive: bool = False,
        priority: int = PRIORITY_NORMAL,
        source: str = "ui",
        owner_task_id: str | None = None,
        ttl_sec: float = 120.0,
        timeout_sec: float = 60.0,
    ) -> dict[str, Any]:
        req_mb = max(0, int(vram_mb))
        budget_mb = self.device_budget_mb(device)
        deadline = time.monotonic() + max(0.1, float(timeout_sec))

        while True:
            with InterprocessFileLock(self._lock_file, timeout=min(15.0, max(1.0, deadline - time.monotonic()))):
                now = now_iso()
                active = self.db.query(
                    "SELECT * FROM gpu_leases WHERE device=? AND status='active'",
                    (device,),
                )
                live_active = []
                for row in active:
                    if str(row["expires_at"]) <= now or not _pid_is_alive(int(row["pid"])):
                        self.db.execute(
                            "UPDATE gpu_leases SET status='expired', released_at=? WHERE lease_id=?",
                            (now, row["lease_id"]),
                        )
                    else:
                        live_active.append(row)

                has_exclusive = any(bool(r["exclusive"]) for r in live_active)
                used_mb = sum(int(r["vram_mb"]) for r in live_active)
                can_grant = (
                    (not live_active if exclusive else (not has_exclusive and (used_mb + req_mb) <= budget_mb))
                )
                if can_grant:
                    lease_id = f"gpu_{uuid.uuid4().hex[:12]}"
                    expires_at = _utc_after(max(5.0, float(ttl_sec)))
                    self.db.execute(
                        """
                        INSERT INTO gpu_leases(
                            lease_id, device, owner_task_id, owner_kind, source, pid,
                            vram_mb, exclusive, priority, status, acquired_at, heartbeat_at, expires_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                        """,
                        (
                            lease_id,
                            device,
                            owner_task_id,
                            owner_kind,
                            source,
                            os.getpid(),
                            req_mb,
                            1 if exclusive else 0,
                            int(priority),
                            now,
                            now,
                            expires_at,
                        ),
                    )
                    return {
                        "lease_id": lease_id,
                        "device": device,
                        "owner_task_id": owner_task_id,
                        "owner_kind": owner_kind,
                        "source": source,
                        "pid": os.getpid(),
                        "vram_mb": req_mb,
                        "exclusive": bool(exclusive),
                        "priority": int(priority),
                        "budget_mb": budget_mb,
                        "used_mb": used_mb + req_mb,
                        "expires_at": expires_at,
                    }

            if time.monotonic() >= deadline:
                raise LeaseTimeoutError(
                    f"Timed out waiting for GPU lease on {device} "
                    f"(requested={req_mb}MB, exclusive={exclusive}, budget={budget_mb}MB)"
                )
            time.sleep(0.05)

    def heartbeat(self, lease_id: str, *, ttl_sec: float = 120.0) -> bool:
        now = now_iso()
        expires_at = _utc_after(max(5.0, float(ttl_sec)))
        with InterprocessFileLock(self._lock_file, timeout=10.0):
            self.db.execute(
                "UPDATE gpu_leases SET heartbeat_at=?, expires_at=? WHERE lease_id=? AND status='active'",
                (now, expires_at, lease_id),
            )
        return True

    def release(self, lease_id: str) -> None:
        now = now_iso()
        with InterprocessFileLock(self._lock_file, timeout=10.0):
            self.db.execute(
                "UPDATE gpu_leases SET status='released', released_at=? WHERE lease_id=? AND status='active'",
                (now, lease_id),
            )

    @contextmanager
    def lease(
        self,
        *,
        owner_kind: str,
        vram_mb: int = 2048,
        device: str = "cuda:0",
        exclusive: bool = False,
        priority: int = PRIORITY_NORMAL,
        source: str = "ui",
        owner_task_id: str | None = None,
        ttl_sec: float = 120.0,
        timeout_sec: float = 60.0,
    ) -> Iterator[dict[str, Any]]:
        info = self.acquire(
            owner_kind=owner_kind,
            vram_mb=vram_mb,
            device=device,
            exclusive=exclusive,
            priority=priority,
            source=source,
            owner_task_id=owner_task_id,
            ttl_sec=ttl_sec,
            timeout_sec=timeout_sec,
        )
        try:
            yield info
        finally:
            self.release(info["lease_id"])


class ConcurrencyManager:
    """Single Control Plane for task scheduling, resource isolation, and GPU leases."""

    def __init__(
        self,
        ws: Workspace,
        db: Database,
        bus: EventBus,
        *,
        settings: Any = None,
        pool_limits: dict[str, dict[str, int]] | None = None,
        vram_budget_mb: int | None = None,
    ):
        self.ws = ws
        self.db = db
        self.bus = bus
        self.settings = settings
        self.locks_dir = ws.p("state", "locks")
        self.locks_dir.mkdir(parents=True, exist_ok=True)

        self.pool_limits = {
            rc: dict((pool_limits or {}).get(rc) or DEFAULT_POOL_LIMITS[rc])
            for rc in RESOURCE_CLASSES
        }
        # Apply persistent settings unless explicit env var overrides
        if self.settings is not None and not os.environ.get("CURATOR_CPU_WORKERS"):
            cfg_cpu = self.settings.get("concurrency.cpu_workers", 4)
            try:
                self.pool_limits["cpu"]["workers"] = max(1, int(cfg_cpu))
            except (TypeError, ValueError):
                pass
        env_gpu_pref = os.environ.get("CURATOR_GPU_PREFERRED")
        if env_gpu_pref is not None:
            self.gpu_preferred = env_gpu_pref.strip().lower() not in ("0", "false", "no")
        elif self.settings is not None:
            self.gpu_preferred = bool(self.settings.get("concurrency.gpu_preferred", True))
        else:
            self.gpu_preferred = True

        env_ram_res = os.environ.get("CURATOR_RAM_RESERVE_MB")
        if env_ram_res and env_ram_res.isdigit():
            self.ram_reserve_mb = max(64, int(env_ram_res))
        elif self.settings is not None:
            self.ram_reserve_mb = max(64, int(self.settings.get("concurrency.ram_reserve_mb", 512) or 512))
        else:
            self.ram_reserve_mb = 512

        self.gpu = GPULeaseManager(ws, db, default_budget_mb=vram_budget_mb)

        self._lock = threading.Lock()
        self._budget_cond = threading.Condition(self._lock)
        self._reserved_cpu_cores = 0
        self._reserved_ram_mb = 0
        self._waiting_for_resources = 0
        self._recent_decisions: list[dict[str, Any]] = []

        self._seq = itertools.count(1)
        self._queues: dict[str, queue.PriorityQueue[_QueuedItem | None]] = {
            rc: queue.PriorityQueue() for rc in RESOURCE_CLASSES
        }
        self._active_counts: dict[str, int] = {rc: 0 for rc in RESOURCE_CLASSES}
        self._running_handles: dict[str, _QueuedItem] = {}
        self._workers: dict[str, list[threading.Thread]] = {rc: [] for rc in RESOURCE_CLASSES}
        self._started = False
        self._stopping = False
        self._apply_thread_env()

    def effective_internal_threads(self) -> int:
        logical = os.cpu_count() or 4
        cpu_w = max(1, int(self.pool_limits["cpu"]["workers"]))
        return max(1, logical // cpu_w)

    def _apply_thread_env(self) -> None:
        n_thr = str(self.effective_internal_threads())
        os.environ["OMP_NUM_THREADS"] = n_thr
        os.environ["OPENBLAS_NUM_THREADS"] = n_thr
        os.environ["MKL_NUM_THREADS"] = n_thr
        os.environ["NUMEXPR_NUM_THREADS"] = n_thr

    def reconfigure(
        self,
        *,
        cpu_workers: int | None = None,
        gpu_preferred: bool | None = None,
        ram_reserve_mb: int | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Dynamically reconfigure CPU workers (min 1), GPU preference, and RAM reserve."""
        patch: dict[str, Any] = {}
        with self._lock:
            if cpu_workers is not None:
                new_w = max(1, min(64, int(cpu_workers)))
                old_w = int(self.pool_limits["cpu"]["workers"])
                self.pool_limits["cpu"]["workers"] = new_w
                patch["cpu_workers"] = new_w
                if self._started:
                    if new_w > old_w:
                        for idx in range(old_w, new_w):
                            t = threading.Thread(
                                target=self._worker_loop,
                                args=("cpu",),
                                name=f"curator-pool-cpu-{idx}",
                                daemon=True,
                            )
                            t.start()
                            self._workers["cpu"].append(t)
                    elif new_w < old_w:
                        for _ in range(old_w - new_w):
                            self._queues["cpu"].put(
                                _QueuedItem(
                                    priority=999999,
                                    seq=next(self._seq),
                                    task_id="__STOP__",
                                    fn=lambda _tc: None,
                                    done_event=threading.Event(),
                                    cancel_event=threading.Event(),
                                    result_box={},
                                )
                            )
            if gpu_preferred is not None:
                self.gpu_preferred = bool(gpu_preferred)
                patch["gpu_preferred"] = self.gpu_preferred
            if ram_reserve_mb is not None:
                self.ram_reserve_mb = max(64, int(ram_reserve_mb))
                patch["ram_reserve_mb"] = self.ram_reserve_mb
            self._apply_thread_env()

        if persist and self.settings is not None and patch:
            self.settings.update({"concurrency": patch})
        return self.get_config()

    def get_config(self) -> dict[str, Any]:
        return {
            "cpu_workers": int(self.pool_limits["cpu"]["workers"]),
            "effective_internal_threads": self.effective_internal_threads(),
            "gpu_preferred": bool(self.gpu_preferred),
            "ram_reserve_mb": int(self.ram_reserve_mb),
            "pool_limits": {rc: dict(v) for rc, v in self.pool_limits.items()},
        }

    def select_backend(
        self,
        tool_key: str,
        *,
        profile: ResourceProfile | None = None,
        n_items: int = 1,
        device: str = "cuda:0",
        force_backend: str | None = None,
    ) -> BackendDecision:
        """GPU-preferred, capability-aware, and cost-aware backend selector."""
        prof = profile or get_resource_profile(tool_key)
        want_gpu = (
            (force_backend == "gpu")
            or (force_backend is None and self.gpu_preferred and prof.preferred_backend == "gpu")
        )
        if force_backend == "cpu" or not want_gpu:
            reason = (
                "Explicitly requested CPU backend"
                if force_backend == "cpu"
                else (
                    "GPU preference disabled by configuration"
                    if prof.preferred_backend == "gpu" and not self.gpu_preferred
                    else "CPU is preferred/cost-optimal for this tool"
                )
            )
            return BackendDecision(
                backend="cpu",
                device="cpu",
                fallback_used=False,
                reason=reason,
                vram_mb=0,
            )

        # Cost-aware batch threshold check (unless force_backend == "gpu")
        if force_backend != "gpu" and n_items < prof.min_items_for_gpu:
            return BackendDecision(
                backend="cpu",
                device="cpu",
                fallback_used=True,
                reason=f"Batch size ({n_items}) below GPU cost threshold ({prof.min_items_for_gpu}); using CPU",
                fallback_reason=f"cost_threshold(n_items={n_items} < {prof.min_items_for_gpu})",
                vram_mb=0,
            )

        cap_ok, cap_reason = probe_gpu_backend_capability(tool_key)
        if not cap_ok:
            if prof.fallback_backend == "cpu" and force_backend != "gpu":
                return BackendDecision(
                    backend="cpu",
                    device="cpu",
                    fallback_used=True,
                    reason=f"Fallback to CPU: {cap_reason}",
                    fallback_reason=cap_reason,
                    vram_mb=0,
                )
            raise BackendUnavailableError(f"GPU backend unavailable for '{tool_key}': {cap_reason}")

        # Check VRAM budget availability on selected device
        budget_mb = self.gpu.device_budget_mb(device)
        active_leases = [l for l in self.gpu.list_leases(active_only=True) if l["device"] == device]
        has_excl = any(bool(l["exclusive"]) for l in active_leases)
        used_mb = sum(int(l["vram_mb"]) for l in active_leases)
        free_budget_mb = max(0, budget_mb - used_mb)

        vram_ok = (not active_leases if prof.exclusive_gpu else (not has_excl and free_budget_mb >= prof.vram_mb))
        if vram_ok:
            return BackendDecision(
                backend="gpu",
                device=device,
                fallback_used=False,
                reason=f"Selected GPU ({device}): {cap_reason} (free_budget={free_budget_mb}MB >= {prof.vram_mb}MB)",
                vram_mb=prof.vram_mb,
            )

        fb_msg = (
            f"GPU {device} busy (exclusive={has_excl}, free_budget={free_budget_mb}MB, needed={prof.vram_mb}MB)"
        )
        if prof.fallback_backend == "cpu" and force_backend != "gpu":
            return BackendDecision(
                backend="cpu",
                device="cpu",
                fallback_used=True,
                reason=f"Fallback to CPU: {fb_msg}",
                fallback_reason=fb_msg,
                vram_mb=0,
            )
        raise BackendUnavailableError(f"GPU {device} unavailable and no fallback enabled: {fb_msg}")

    def _avail_ram_mb(self) -> float:
        try:
            import psutil

            return psutil.virtual_memory().available / (1024 * 1024)
        except Exception:
            return 16384.0

    def _acquire_host_budget(
        self,
        profile: ResourceProfile,
        cancel_event: threading.Event,
        timeout: float = 30.0,
    ) -> tuple[int, int]:
        req_ram = max(0, int(profile.ram_mb))
        req_cpu = max(1, int(profile.cpu_cores))
        logical_cores = max(1, os.cpu_count() or 4)
        deadline = time.monotonic() + max(0.2, float(timeout))

        with self._budget_cond:
            # Fail fast if requested RAM exceeds total currently available RAM even with 0 reservations
            sys_avail_now = self._avail_ram_mb()
            if req_ram > 0 and (sys_avail_now - self.ram_reserve_mb) < req_ram and self._reserved_ram_mb == 0:
                raise ResourceBudgetError(
                    f"Insufficient RAM: task requires {req_ram}MB, available={sys_avail_now:.0f}MB (reserve={self.ram_reserve_mb}MB)"
                )

            waited = False
            try:
                while True:
                    if cancel_event.is_set():
                        raise TaskCancelledError("Cancelled while waiting for host resources")
                    sys_avail = self._avail_ram_mb()
                    ram_ok = (req_ram == 0) or ((sys_avail - self.ram_reserve_mb - self._reserved_ram_mb) >= req_ram)
                    cpu_ok = (self._reserved_cpu_cores + req_cpu) <= logical_cores or self._reserved_cpu_cores == 0
                    if ram_ok and cpu_ok:
                        self._reserved_cpu_cores += req_cpu
                        self._reserved_ram_mb += req_ram
                        return req_cpu, req_ram
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise ResourceBudgetError(
                            f"Timed out waiting for host resources (req_ram={req_ram}MB, req_cpu={req_cpu}, "
                            f"reserved_ram={self._reserved_ram_mb}MB, avail_ram={sys_avail:.0f}MB)"
                        )
                    if not waited:
                        self._waiting_for_resources += 1
                        waited = True
                    self._budget_cond.wait(timeout=min(0.1, rem))
            finally:
                if waited:
                    self._waiting_for_resources = max(0, self._waiting_for_resources - 1)

    def _release_host_budget(self, cpu_cores: int, ram_mb: int) -> None:
        with self._budget_cond:
            self._reserved_cpu_cores = max(0, self._reserved_cpu_cores - max(0, int(cpu_cores)))
            self._reserved_ram_mb = max(0, self._reserved_ram_mb - max(0, int(ram_mb)))
            self._budget_cond.notify_all()

    def file_lock(self, name: str, *, timeout: float = 30.0) -> InterprocessFileLock:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in name)
        return InterprocessFileLock(self.locks_dir / f"{safe}.lock", timeout=timeout)

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._stopping = False
            self.recover_stale_state()
            for rc in RESOURCE_CLASSES:
                n_workers = max(1, int(self.pool_limits[rc]["workers"]))
                self._workers[rc] = []
                for idx in range(n_workers):
                    t = threading.Thread(
                        target=self._worker_loop,
                        args=(rc,),
                        name=f"curator-pool-{rc}-{idx}",
                        daemon=True,
                    )
                    t.start()
                    self._workers[rc].append(t)
            self._started = True

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            if not self._started:
                return
            self._stopping = True
            workers: list[threading.Thread] = []
            for rc in RESOURCE_CLASSES:
                n_workers = max(1, len(self._workers[rc]))
                for _ in range(n_workers):
                    self._queues[rc].put(
                        _QueuedItem(
                            priority=999999,
                            seq=next(self._seq),
                            task_id="__STOP__",
                            fn=lambda _tc: None,
                            done_event=threading.Event(),
                            cancel_event=threading.Event(),
                            result_box={},
                        )
                    )
                workers.extend(self._workers[rc])
                self._workers[rc] = []
            self._started = False
        deadline = time.monotonic() + timeout
        for w in workers:
            rem = max(0.05, deadline - time.monotonic())
            w.join(timeout=rem)

    def recover_stale_state(self) -> dict[str, int]:
        """Mark tasks left in running/queued by dead PIDs as interrupted and expire stale GPU leases."""
        now = now_iso()
        interrupted = 0
        with self.file_lock("task_registry", timeout=15.0):
            rows = self.db.query("SELECT id, pid, status FROM tasks WHERE status IN ('running', 'queued')")
            for r in rows:
                pid = r.get("pid")
                if pid is None or not _pid_is_alive(int(pid)):
                    self.db.execute(
                        """
                        UPDATE tasks
                        SET status='interrupted', error=?, updated_at=?, finished_at=?
                        WHERE id=? AND status IN ('running', 'queued')
                        """,
                        ("Recovered after process exit/restart", now, now, r["id"]),
                    )
                    interrupted += 1
        expired_leases = self.gpu.recover_stale_leases()
        return {"interrupted_tasks": interrupted, "expired_leases": expired_leases}

    def _row_to_task(self, row: dict[str, Any] | None) -> dict[str, Any] | None:
        if not row:
            return None
        out = dict(row)
        out["payload"] = jload(out.pop("payload_json", "{}"), {})
        res_raw = out.pop("result_json", None)
        out["result"] = jload(res_raw, None) if res_raw is not None else None
        out["cancel_requested"] = bool(out.get("cancel_requested"))
        return out

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        row = self.db.one("SELECT * FROM tasks WHERE id=?", (task_id,))
        return self._row_to_task(row)

    def list_tasks(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
        resource_class: str | None = None,
        source: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        wheres = ["1=1"]
        params: list[Any] = []
        if status:
            wheres.append("status = ?")
            params.append(status)
        if kind:
            wheres.append("kind = ?")
            params.append(kind)
        if resource_class:
            wheres.append("resource_class = ?")
            params.append(resource_class)
        if source:
            wheres.append("source = ?")
            params.append(source)
        params.append(max(1, min(500, int(limit))))
        rows = self.db.query(
            f"SELECT * FROM tasks WHERE {' AND '.join(wheres)} ORDER BY created_at DESC LIMIT ?",
            params,
        )
        return [self._row_to_task(r) for r in rows if r]  # type: ignore[misc]

    def register_external_task(
        self,
        *,
        kind: str,
        resource_class: str,
        source: str = "ui",
        actor: str = "user",
        priority: int = PRIORITY_NORMAL,
        idempotency_key: str | None = None,
        payload: dict[str, Any] | None = None,
        stage: str = "Starting...",
    ) -> tuple[dict[str, Any], bool]:
        """Register a task managed by an existing background thread (e.g. PreFlyManager)."""
        rc = resource_class if resource_class in RESOURCE_CLASSES else "cpu"
        now = now_iso()
        with self.file_lock("task_registry", timeout=15.0):
            if idempotency_key:
                existing = self.db.one(
                    "SELECT * FROM tasks WHERE idempotency_key=? AND status IN ('queued', 'running') ORDER BY created_at DESC LIMIT 1",
                    (idempotency_key,),
                )
                if existing and _pid_is_alive(existing.get("pid")):
                    return self._row_to_task(existing) or {}, True

            task_id = f"tsk_{uuid.uuid4().hex[:12]}"
            self.db.execute(
                """
                INSERT INTO tasks(
                    id, kind, resource_class, status, priority, source, actor,
                    idempotency_key, progress, stage, payload_json, pid, created_at, started_at, updated_at
                )
                VALUES (?, ?, ?, 'running', ?, ?, ?, ?, 0.0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    kind,
                    rc,
                    int(priority),
                    source,
                    actor,
                    idempotency_key,
                    stage,
                    jdump(payload or {}),
                    os.getpid(),
                    now,
                    now,
                    now,
                ),
            )
        task = self.get_task(task_id) or {}
        self.bus.publish("task", task)
        return task, False

    def finish_external_task(
        self,
        task_id: str,
        *,
        status: str = "completed",
        result: Any = None,
        error: str | None = None,
        stage: str | None = None,
    ) -> dict[str, Any] | None:
        now = now_iso()
        prog = 1.0 if status == "completed" else None
        sets = ["status=?", "updated_at=?", "finished_at=?"]
        params: list[Any] = [status, now, now]
        if result is not None:
            sets.append("result_json=?")
            params.append(jdump(result))
        if error is not None:
            sets.append("error=?")
            params.append(str(error)[:2000])
        if stage is not None:
            sets.append("stage=?")
            params.append(stage)
        if prog is not None:
            sets.append("progress=?")
            params.append(prog)
        params.append(task_id)
        self.db.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id=?", params)
        task = self.get_task(task_id)
        if task:
            self.bus.publish("task", task)
        return task

    def update_task_progress(self, task_id: str, *, progress: float | None = None, stage: str | None = None) -> None:
        now = now_iso()
        sets = ["updated_at=?"]
        params: list[Any] = [now]
        if progress is not None:
            sets.append("progress=?")
            params.append(max(0.0, min(1.0, float(progress))))
        if stage is not None:
            sets.append("stage=?")
            params.append(str(stage))
        params.append(task_id)
        self.db.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id=?", params)
        task = self.get_task(task_id)
        if task:
            self.bus.publish("task", task)

    def submit(
        self,
        *,
        kind: str,
        resource_class: str,
        fn: Callable[[TaskContext], Any],
        priority: int = PRIORITY_NORMAL,
        source: str = "ui",
        actor: str = "user",
        idempotency_key: str | None = None,
        payload: dict[str, Any] | None = None,
        profile: ResourceProfile | None = None,
        backend_decision: BackendDecision | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Submit a task to its isolated resource pool with idempotency, Resource Profile, and backpressure."""
        if resource_class not in RESOURCE_CLASSES:
            raise ValueError(f"Unknown resource_class '{resource_class}'. Must be one of {RESOURCE_CLASSES}.")
        if not self._started:
            self.start()

        prof = profile or get_resource_profile(kind)
        dec_dict = backend_decision.to_dict() if backend_decision else None
        full_payload = dict(payload or {})
        full_payload["resource_profile"] = prof.to_dict()
        if dec_dict:
            full_payload["backend"] = dec_dict

        now = now_iso()
        with self.file_lock("task_registry", timeout=15.0):
            if idempotency_key:
                existing = self.db.one(
                    "SELECT * FROM tasks WHERE idempotency_key=? AND status IN ('queued', 'running') ORDER BY created_at DESC LIMIT 1",
                    (idempotency_key,),
                )
                if existing and _pid_is_alive(existing.get("pid")):
                    return self._row_to_task(existing) or {}, True

            max_q = int(self.pool_limits[resource_class]["max_queue"])
            if self._queues[resource_class].qsize() >= max_q:
                raise BackpressureError(
                    f"Resource queue '{resource_class}' is full ({max_q} queued tasks). Retry later."
                )

            task_id = f"tsk_{uuid.uuid4().hex[:12]}"
            self.db.execute(
                """
                INSERT INTO tasks(
                    id, kind, resource_class, status, priority, source, actor,
                    idempotency_key, progress, stage, payload_json, pid, created_at, updated_at
                )
                VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, 0.0, 'Queued', ?, ?, ?, ?)
                """,
                (
                    task_id,
                    kind,
                    resource_class,
                    int(priority),
                    source,
                    actor,
                    idempotency_key,
                    jdump(full_payload),
                    os.getpid(),
                    now,
                    now,
                ),
            )

        item = _QueuedItem(
            priority=int(priority),
            seq=next(self._seq),
            task_id=task_id,
            fn=fn,
            done_event=threading.Event(),
            cancel_event=threading.Event(),
            result_box={},
            profile=prof,
            backend_decision=dec_dict,
        )
        with self._lock:
            self._running_handles[task_id] = item
            if dec_dict:
                self._recent_decisions.append({"task_id": task_id, "kind": kind, "source": source, **dec_dict})
                if len(self._recent_decisions) > 40:
                    self._recent_decisions = self._recent_decisions[-40:]
        self._queues[resource_class].put(item)
        task = self.get_task(task_id) or {}
        self.bus.publish("task", task)
        return task, False

    def run_sync(
        self,
        *,
        kind: str,
        resource_class: str,
        fn: Callable[[TaskContext], Any],
        priority: int = PRIORITY_INTERACTIVE,
        source: str = "ui",
        actor: str = "user",
        idempotency_key: str | None = None,
        payload: dict[str, Any] | None = None,
        profile: ResourceProfile | None = None,
        backend_decision: BackendDecision | None = None,
        timeout: float = 120.0,
    ) -> tuple[dict[str, Any], Any]:
        """Submit to the isolated resource pool and wait for completion (deduplicating if already active)."""
        task, deduplicated = self.submit(
            kind=kind,
            resource_class=resource_class,
            fn=fn,
            priority=priority,
            source=source,
            actor=actor,
            idempotency_key=idempotency_key,
            payload=payload,
            profile=profile,
            backend_decision=backend_decision,
        )
        task_id = task["id"]
        handle = self._running_handles.get(task_id)
        if handle is not None:
            if not handle.done_event.wait(timeout=timeout):
                raise TimeoutError(f"Task {task_id} ({kind}) did not finish within {timeout}s")
            if "error" in handle.result_box:
                raise handle.result_box["error"]
            final_task = self.get_task(task_id) or task
            return final_task, handle.result_box.get("value")

        # Cross-process deduplicated task: poll SQLite until terminal status
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            cur = self.get_task(task_id)
            if cur and cur["status"] in ("completed", "failed", "cancelled", "interrupted"):
                if cur["status"] != "completed":
                    raise RuntimeError(cur.get("error") or f"Task {task_id} ended with status={cur['status']}")
                return cur, cur.get("result")
            time.sleep(0.05)
        raise TimeoutError(f"Deduplicated task {task_id} did not finish within {timeout}s")

    def cancel(self, task_id: str) -> dict[str, Any] | None:
        now = now_iso()
        cur = self.get_task(task_id)
        if not cur:
            return None
        if cur["status"] in ("completed", "failed", "cancelled", "interrupted"):
            return cur
        with self._lock:
            handle = self._running_handles.get(task_id)
            if handle is not None:
                handle.cancel_event.set()
        if cur["status"] == "queued":
            self.db.execute(
                "UPDATE tasks SET status='cancelled', cancel_requested=1, stage='Cancelled', updated_at=?, finished_at=? WHERE id=? AND status='queued'",
                (now, now, task_id),
            )
        else:
            self.db.execute(
                "UPDATE tasks SET cancel_requested=1, stage='Cancelling...', updated_at=? WHERE id=?",
                (now, task_id),
            )
        updated = self.get_task(task_id)
        if updated:
            self.bus.publish("task", updated)
        return updated

    def _worker_loop(self, resource_class: str) -> None:
        q = self._queues[resource_class]
        while True:
            item = q.get()
            if item is None or item.task_id == "__STOP__":
                q.task_done()
                return
            try:
                cur = self.db.one("SELECT status, cancel_requested FROM tasks WHERE id=?", (item.task_id,))
                if item.cancel_event.is_set() or (cur and (cur["status"] == "cancelled" or cur["cancel_requested"])):
                    now = now_iso()
                    self.db.execute(
                        "UPDATE tasks SET status='cancelled', stage='Cancelled', updated_at=?, finished_at=? WHERE id=?",
                        (now, now, item.task_id),
                    )
                    item.result_box["error"] = TaskCancelledError(f"Task {item.task_id} cancelled")
                    t_pub = self.get_task(item.task_id)
                    if t_pub:
                        self.bus.publish("task", t_pub)
                    continue

                alloc_cpu, alloc_ram = 0, 0
                gpu_lease_id: str | None = None
                try:
                    alloc_cpu, alloc_ram = self._acquire_host_budget(item.profile, item.cancel_event, timeout=30.0)
                    # Reserve VRAM ONLY when the resolved backend actually uses GPU
                    if (
                        item.backend_decision
                        and item.backend_decision.get("backend_used") == "gpu"
                        and int(item.backend_decision.get("vram_reserved_mb") or 0) > 0
                    ):
                        lease = self.gpu.acquire(
                            owner_kind=item.task_id,
                            vram_mb=int(item.backend_decision["vram_reserved_mb"]),
                            device=str(item.backend_decision.get("device") or "cuda:0"),
                            exclusive=item.profile.exclusive_gpu,
                            priority=item.priority,
                            source="control_plane",
                            owner_task_id=item.task_id,
                            ttl_sec=180.0,
                            timeout_sec=30.0,
                        )
                        gpu_lease_id = lease["lease_id"]

                    with self._lock:
                        self._active_counts[resource_class] += 1
                    now = now_iso()
                    self.db.execute(
                        "UPDATE tasks SET status='running', stage='Running', started_at=?, updated_at=?, pid=? WHERE id=?",
                        (now, now, os.getpid(), item.task_id),
                    )
                    t_start = self.get_task(item.task_id)
                    if t_start:
                        self.bus.publish("task", t_start)

                    ctx = TaskContext(task_id=item.task_id, manager=self, cancel_event=item.cancel_event)
                    val = item.fn(ctx)
                    now_end = now_iso()
                    self.db.execute(
                        "UPDATE tasks SET status='completed', progress=1.0, stage='Completed', result_json=?, updated_at=?, finished_at=? WHERE id=?",
                        (jdump(val), now_end, now_end, item.task_id),
                    )
                    item.result_box["value"] = val
                except TaskCancelledError as exc:
                    now_end = now_iso()
                    self.db.execute(
                        "UPDATE tasks SET status='cancelled', stage='Cancelled', error=?, updated_at=?, finished_at=? WHERE id=?",
                        (str(exc), now_end, now_end, item.task_id),
                    )
                    item.result_box["error"] = exc
                except Exception as exc:
                    now_end = now_iso()
                    self.db.execute(
                        "UPDATE tasks SET status='failed', stage='Failed', error=?, updated_at=?, finished_at=? WHERE id=?",
                        (str(exc)[:2000], now_end, now_end, item.task_id),
                    )
                    item.result_box["error"] = exc
                finally:
                    if gpu_lease_id is not None:
                        self.gpu.release(gpu_lease_id)
                    if alloc_cpu or alloc_ram:
                        self._release_host_budget(alloc_cpu, alloc_ram)
                    with self._lock:
                        self._active_counts[resource_class] = max(0, self._active_counts[resource_class] - 1)
                    t_end = self.get_task(item.task_id)
                    if t_end:
                        self.bus.publish("task", t_end)
            finally:
                item.done_event.set()
                with self._lock:
                    self._running_handles.pop(item.task_id, None)
                q.task_done()

    def status(self) -> dict[str, Any]:
        leases = self.gpu.list_leases(active_only=True)
        pools = {}
        with self._lock:
            for rc in RESOURCE_CLASSES:
                pools[rc] = {
                    "workers": int(self.pool_limits[rc]["workers"]),
                    "active": int(self._active_counts[rc]),
                    "queued": int(self._queues[rc].qsize()),
                    "max_queue": int(self.pool_limits[rc]["max_queue"]),
                }
            res_cpu = int(self._reserved_cpu_cores)
            res_ram = int(self._reserved_ram_mb)
            waiting = int(self._waiting_for_resources)
            recent_dec = list(self._recent_decisions[-15:])

        logical_cores = os.cpu_count() or 4
        try:
            import psutil

            vm = psutil.virtual_memory()
            ram_total_mb = round(vm.total / (1024 * 1024), 1)
            ram_avail_mb = round(vm.available / (1024 * 1024), 1)
            cpu_pct = round(psutil.cpu_percent(interval=None), 1)
            phys_cores = psutil.cpu_count(logical=False) or logical_cores
        except Exception:
            ram_total_mb, ram_avail_mb, cpu_pct, phys_cores = 0.0, 0.0, 0.0, logical_cores

        by_device: dict[str, dict[str, Any]] = {}
        for l in leases:
            dev = str(l["device"])
            d_ent = by_device.setdefault(
                dev,
                {"device": dev, "budget_mb": self.gpu.device_budget_mb(dev), "reserved_vram_mb": 0, "active_leases": 0},
            )
            d_ent["reserved_vram_mb"] += int(l["vram_mb"])
            d_ent["active_leases"] += 1
        if "cuda:0" not in by_device:
            by_device["cuda:0"] = {
                "device": "cuda:0",
                "budget_mb": self.gpu.device_budget_mb("cuda:0"),
                "reserved_vram_mb": 0,
                "active_leases": 0,
            }

        active_tasks = self.list_tasks(status="running", limit=30)
        queued_tasks = self.list_tasks(status="queued", limit=30)
        return {
            "ok": True,
            "pid": os.getpid(),
            "workspace": str(self.ws.root),
            "config": self.get_config(),
            "pools": pools,
            "cpu": {
                "logical_cores": logical_cores,
                "physical_cores": phys_cores,
                "reserved_cores": res_cpu,
                "available_cores": max(0, logical_cores - res_cpu),
                "effective_internal_threads": self.effective_internal_threads(),
                "system_util_pct": cpu_pct,
            },
            "ram": {
                "total_mb": ram_total_mb,
                "available_mb": ram_avail_mb,
                "reserved_mb": res_ram,
                "reserve_floor_mb": self.ram_reserve_mb,
            },
            "gpu": {
                "default_budget_mb": self.gpu.device_budget_mb("cuda:0"),
                "active_leases": leases,
                "used_vram_mb": sum(int(l["vram_mb"]) for l in leases),
                "by_device": by_device,
            },
            "waiting_for_resources": waiting,
            "recent_backend_decisions": recent_dec,
            "resource_profiles": {k: v.to_dict() for k, v in TOOL_RESOURCE_PROFILES.items()},
            "active_tasks": active_tasks,
            "queued_tasks": queued_tasks,
        }
