"""Detecção de hardware e plano de execução.

Ordem de preferência por backend: torch-cuda -> onnx-cuda -> onnx-cpu -> torch-cpu.
Nada aqui exige torch/onnxruntime instalados: cada detecção falha de forma isolada.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

NVSMI_FIELDS = [
    "index", "name", "memory.total", "memory.used", "memory.free", "driver_version",
    "pcie.link.gen.current", "pcie.link.gen.max", "pcie.link.width.current", "pcie.link.width.max",
    "temperature.gpu", "utilization.gpu", "power.draw", "power.limit",
]


def _num(v: str) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def nvidia_smi() -> tuple[list[dict[str, Any]], str | None]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return [], "nvidia-smi não encontrado"
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={','.join(NVSMI_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except Exception as exc:
        return [], f"nvidia-smi falhou: {exc}"
    if out.returncode != 0:
        return [], (out.stderr or out.stdout).strip()
    gpus = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < len(NVSMI_FIELDS):
            continue
        row = dict(zip(NVSMI_FIELDS, parts))
        gpus.append({
            "id": f"cuda:{row['index']}",
            "name": row["name"],
            "memory_total_mb": _num(row["memory.total"]),
            "memory_used_mb": _num(row["memory.used"]),
            "memory_free_mb": _num(row["memory.free"]),
            "driver": row["driver_version"],
            "pcie": {
                "gen": _num(row["pcie.link.gen.current"]), "gen_max": _num(row["pcie.link.gen.max"]),
                "width": _num(row["pcie.link.width.current"]), "width_max": _num(row["pcie.link.width.max"]),
            },
            "temperature_c": _num(row["temperature.gpu"]),
            "utilization_pct": _num(row["utilization.gpu"]),
            "power_w": _num(row["power.draw"]),
            "power_limit_w": _num(row["power.limit"]),
        })
    return gpus, None


def torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False}
    try:
        import torch  # noqa: WPS433
    except Exception as exc:
        info["error"] = str(exc).splitlines()[0][:200]
        return info
    info.update(available=True, version=torch.__version__, cuda_version=getattr(torch.version, "cuda", None),
                cuda_available=bool(torch.cuda.is_available()), devices=[])
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            dev = {"id": f"cuda:{i}", "name": p.name, "total_gb": round(p.total_memory / 1024**3, 2),
                   "capability": f"{p.major}.{p.minor}"}
            try:
                dev["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            except Exception:
                dev["bf16_supported"] = None
            info["devices"].append(dev)
    return info


def onnx_info() -> dict[str, Any]:
    try:
        import onnxruntime as ort  # noqa: WPS433
    except Exception as exc:
        return {"available": False, "error": str(exc).splitlines()[0][:200]}
    preload_fn = getattr(ort, "preload_dlls", None)
    if callable(preload_fn):
        try:
            preload_fn(cuda=True, cudnn=True, msvc=True)
        except Exception:
            pass
    return {"available": True, "version": ort.__version__, "providers": ort.get_available_providers()}


def system_info() -> dict[str, Any]:
    mem_total = mem_avail = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            vals = {line.split(":")[0]: int(line.split()[1]) for line in fh if ":" in line}
        mem_total = round(vals.get("MemTotal", 0) / 1024**2, 2)
        mem_avail = round(vals.get("MemAvailable", 0) / 1024**2, 2)
    except Exception:
        pass
    cpu_name = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "env_backend": os.environ.get("CURATOR_ACTIVE_BACKEND") or os.environ.get("CONDA_DEFAULT_ENV"),
        "cpu": cpu_name,
        "cpu_threads": os.cpu_count(),
        "ram_total_gb": mem_total,
        "ram_available_gb": mem_avail,
    }


def _bench_for_device(bench: dict[str, Any] | None, device: str | None) -> dict[str, Any] | None:
    if not isinstance(bench, dict):
        return None
    if device and isinstance(bench.get(device), dict):
        return bench[device]
    if "device" in bench and (not device or bench.get("device") == device):
        return bench
    return None


def execution_plan(
    gpus: list[dict[str, Any]],
    torch_: dict[str, Any],
    onnx: dict[str, Any],
    bench: dict[str, Any] | None = None,
    *,
    disabled_gpus: list[str] | None = None,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    warnings: list[str] = []
    disabled = set(disabled_gpus or [])
    enabled_gpus = [g for g in gpus if g.get("id") not in disabled]
    enabled_gpu_ids = [str(g["id"]) for g in enabled_gpus]

    torch_cuda = bool(torch_.get("cuda_available")) and bool(enabled_gpus)
    providers = onnx.get("providers") or []
    onnx_cuda = ("CUDAExecutionProvider" in providers) and bool(enabled_gpus)

    order: list[str] = []
    if torch_cuda:
        order.append("torch-cuda")
    if onnx_cuda:
        order.append("onnx-cuda")
    if allow_cpu and onnx.get("available"):
        order.append("onnx-cpu")
    if allow_cpu and torch_.get("available"):
        order.append("torch-cpu")

    torch_device: str | None = None
    if torch_cuda:
        torch_device = enabled_gpu_ids[0]
    elif allow_cpu and torch_.get("available"):
        torch_device = "cpu"

    precision = "fp32"
    active_bench = _bench_for_device(bench, torch_device)
    if torch_cuda:
        precision = "fp16"
        dev_meta = next((d for d in (torch_.get("devices") or []) if d.get("id") == torch_device), {})
        if dev_meta.get("bf16_supported"):
            precision = "bf16"
        if active_bench and active_bench.get("best_precision"):
            precision = active_bench["best_precision"]
    elif torch_device == "cpu" and active_bench and active_bench.get("best_precision"):
        precision = active_bench["best_precision"]

    if enabled_gpus and not bool(torch_.get("cuda_available")):
        warnings.append("NVIDIA GPU detected, but PyTorch CUDA is unavailable. Run ./repair.sh torch.")
    if enabled_gpus and onnx.get("available") and "CUDAExecutionProvider" not in providers:
        warnings.append("ONNX Runtime lacks CUDAExecutionProvider. Run ./repair.sh onnx.")
    if not order:
        warnings.append("No active compute device enabled (enable a GPU or turn on CPU inference).")

    onnx_providers: list[str] = []
    if onnx_cuda:
        onnx_providers.append("CUDAExecutionProvider")
    if allow_cpu and onnx.get("available"):
        onnx_providers.append("CPUExecutionProvider")

    return {
        "backend_order": order,
        "torch_device": torch_device,
        "enabled_gpus": enabled_gpu_ids,
        "disabled_gpus": sorted(disabled),
        "allow_cpu": bool(allow_cpu),
        "onnx_providers": onnx_providers,
        "precision": precision,
        "warnings": warnings,
    }


def benchmark(device: str = "auto", size: int = 4096, iters: int = 10) -> dict[str, Any]:
    """Mede TFLOPS/GFLOPS de matmul por precisão no dispositivo escolhido (`cuda:0`, `cuda:1`, `cpu` ou `auto`)."""
    try:
        import torch  # noqa: WPS433
    except Exception as exc:
        return {"error": f"torch unavailable: {exc}"}

    target = device
    if target == "auto":
        target = "cuda:0" if torch.cuda.is_available() else "cpu"
    if target.startswith("cuda") and not torch.cuda.is_available():
        return {"device": target, "error": "CUDA is not available in PyTorch"}

    if target == "cpu":
        size = min(size, 1024)
        iters = min(iters, 6)

    results: dict[str, Any] = {"device": target, "size": size}
    dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    for name, dt in dtypes.items():
        try:
            a = torch.randn(size, size, device=target, dtype=dt)
            b = torch.randn(size, size, device=target, dtype=dt)
            for _ in range(2):
                _ = a @ b
            if target != "cpu":
                torch.cuda.synchronize(target)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = a @ b
            if target != "cpu":
                torch.cuda.synchronize(target)
            dt_s = max(1e-9, time.perf_counter() - t0)
            tflops = (2 * size**3 * iters) / dt_s / 1e12
            results[name] = round(tflops, 4 if target == "cpu" else 2)
        except Exception as exc:
            results[name] = None
            results[f"{name}_error"] = str(exc)[:200]
    valid = {k: v for k, v in results.items() if k in dtypes and v}
    if valid:
        results["best_precision"] = max(valid, key=valid.get)
    return results


def detect(
    bench: dict[str, Any] | None = None,
    *,
    disabled_gpus: list[str] | None = None,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    gpus, err = nvidia_smi()
    disabled = set(disabled_gpus or [])
    for g in gpus:
        g["enabled"] = g.get("id") not in disabled
    t = torch_info()
    o = onnx_info()

    # Normaliza mapa de benchmarks por dispositivo (retrocompatível com formato antigo plano)
    benchmarks: dict[str, Any] = {}
    if isinstance(bench, dict):
        if "device" in bench:
            benchmarks[str(bench["device"])] = bench
        else:
            benchmarks = {k: v for k, v in bench.items() if isinstance(v, dict)}

    plan = execution_plan(gpus, t, o, benchmarks, disabled_gpus=list(disabled), allow_cpu=allow_cpu)
    return {
        "system": system_info(),
        "gpus": gpus,
        "nvidia_smi_error": err,
        "torch": t,
        "onnxruntime": o,
        "benchmark": _bench_for_device(benchmarks, plan.get("torch_device")),
        "benchmarks": benchmarks,
        "plan": plan,
    }


if __name__ == "__main__":
    dev = "cpu" if "--cpu" in sys.argv else "auto"
    b = benchmark(device=dev) if "--benchmark" in sys.argv else None
    print(json.dumps(detect(b), indent=2, ensure_ascii=False))
