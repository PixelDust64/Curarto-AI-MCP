#!/usr/bin/env python3
"""Reproducible CPU, RAM, and real GPU/VRAM load simulator for integration tests.

Safety guarantees:
  - Hard caps on duration (max 30s), RAM allocation (max 2048 MB), and VRAM allocation (max 4096 MB)
  - Real CUDA tensor allocation + matrix multiplication on GPU (never mocked)
  - Guaranteed cleanup of RAM buffers, GPU tensors, and `torch.cuda.empty_cache()` in `finally`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Any

MAX_DURATION_S = 30.0
MAX_RAM_MB = 2048
MAX_VRAM_MB = 4096


def run_cpu_load(duration_s: float = 0.5) -> dict[str, Any]:
    dur = max(0.05, min(MAX_DURATION_S, float(duration_s)))
    t0 = time.perf_counter()
    iters = 0
    payload = b"curator-cpu-load-block" * 256
    while (time.perf_counter() - t0) < dur:
        hashlib.sha256(payload).digest()
        iters += 1
    return {"mode": "cpu", "ok": True, "elapsed_s": round(time.perf_counter() - t0, 4), "iterations": iters}


def run_ram_load(ram_mb: int = 64, duration_s: float = 0.3) -> dict[str, Any]:
    mb = max(1, min(MAX_RAM_MB, int(ram_mb)))
    dur = max(0.05, min(MAX_DURATION_S, float(duration_s)))
    t0 = time.perf_counter()
    buf: bytearray | None = None
    try:
        buf = bytearray(mb * 1024 * 1024)
        # Touch pages so OS commits RSS
        for off in range(0, len(buf), 4096):
            buf[off] = 1
        time.sleep(dur)
        return {"mode": "ram", "ok": True, "allocated_mb": mb, "elapsed_s": round(time.perf_counter() - t0, 4)}
    finally:
        buf = None


def run_gpu_load(vram_mb: int = 128, duration_s: float = 0.5, device: str = "cuda:0") -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"mode": "gpu", "ok": False, "error": "CUDA GPU not available"}

    mb = max(16, min(MAX_VRAM_MB, int(vram_mb)))
    dur = max(0.05, min(MAX_DURATION_S, float(duration_s)))
    dev = torch.device(device)
    t0 = time.perf_counter()
    buf_tensor = None
    a = None
    b = None
    c = None
    try:
        torch.cuda.synchronize(dev)
        before_mb = round(torch.cuda.memory_allocated(dev) / (1024 * 1024), 2)
        # Allocate real VRAM buffer (`float32` = 4 bytes/elem)
        n_elems = (mb * 1024 * 1024) // 4
        buf_tensor = torch.ones(n_elems, dtype=torch.float32, device=dev)
        # Perform real CUDA compute (matmul loop)
        a = torch.randn((512, 512), dtype=torch.float32, device=dev)
        b = torch.randn((512, 512), dtype=torch.float32, device=dev)
        t_loop = time.perf_counter()
        ops = 0
        while ops == 0 or (time.perf_counter() - t_loop) < dur:
            c = a @ b
            ops += 1
        torch.cuda.synchronize(dev)
        peak_mb = round(torch.cuda.memory_allocated(dev) / (1024 * 1024), 2)
        return {
            "mode": "gpu",
            "ok": True,
            "device": str(dev),
            "requested_vram_mb": mb,
            "vram_before_mb": before_mb,
            "vram_allocated_mb": peak_mb,
            "vram_delta_mb": round(peak_mb - before_mb, 2),
            "matmul_ops": ops,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
    finally:
        del buf_tensor, a, b, c
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe CPU/RAM/GPU load simulator for CuratorAI integration tests.")
    ap.add_argument("--mode", choices=["cpu", "ram", "gpu", "mixed"], default="cpu")
    ap.add_argument("--duration", type=float, default=0.4)
    ap.add_argument("--ram-mb", type=int, default=64)
    ap.add_argument("--vram-mb", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.mode == "cpu":
        out: Any = run_cpu_load(args.duration)
    elif args.mode == "ram":
        out = run_ram_load(args.ram_mb, args.duration)
    elif args.mode == "gpu":
        out = run_gpu_load(args.vram_mb, args.duration, args.device)
    else:
        out = {
            "mode": "mixed",
            "cpu": run_cpu_load(args.duration * 0.5),
            "ram": run_ram_load(args.ram_mb, args.duration * 0.5),
            "gpu": run_gpu_load(args.vram_mb, args.duration * 0.5, args.device),
        }
    print(json.dumps(out, indent=2))
    ok = out.get("ok", True) if args.mode != "mixed" else (out["cpu"]["ok"] and out["ram"]["ok"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
