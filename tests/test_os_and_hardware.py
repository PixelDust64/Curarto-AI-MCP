"""Unit tests for OS detection, multi-GPU visibility, CPU opt-in, and CPU/GPU benchmarks."""
from __future__ import annotations

import os
import platform
import shutil
import sys

from curator import hardware


def test_operating_system_and_python_runtime() -> None:
    """Validates OS type, CPU architecture, Python >= 3.11, and basic host resources."""
    sys_name = platform.system()
    assert sys_name in {"Linux", "Windows", "Darwin"}, f"Unexpected OS: {sys_name}"

    arch = platform.machine().lower()
    assert arch in {"x86_64", "amd64", "aarch64", "arm64"}, f"Unexpected CPU architecture: {arch}"
    assert sys.version_info >= (3, 11), f"Python >= 3.11 is required, got {sys.version}"

    info = hardware.system_info()
    assert info["os"].startswith(sys_name)
    assert info["python"].startswith(f"{sys.version_info.major}.{sys.version_info.minor}")
    assert isinstance(info["cpu_threads"], int) and info["cpu_threads"] >= 1

    if sys_name == "Linux":
        assert info["ram_total_gb"] is not None and info["ram_total_gb"] > 0
        assert info["ram_available_gb"] is not None and info["ram_available_gb"] > 0


def test_disk_usage_on_workspace_partition() -> None:
    du = shutil.disk_usage(os.getcwd())
    assert du.total > 0 and du.free >= 0 and du.used > 0


def test_execution_plan_multi_gpu_visibility_and_no_vendor_warnings() -> None:
    """Disabling cuda:0 routes execution to cuda:1 without vendor/PCIe warnings."""
    mock_gpus = [
        {"id": "cuda:0", "name": "NVIDIA CMP 170HX", "pcie": {"gen": 2.0, "width": 4.0}},
        {"id": "cuda:1", "name": "NVIDIA RTX 4090", "pcie": {"gen": 4.0, "width": 16.0}},
    ]
    mock_torch = {
        "available": True,
        "version": "2.11.0+cu128",
        "cuda_available": True,
        "devices": [
            {"id": "cuda:0", "bf16_supported": True},
            {"id": "cuda:1", "bf16_supported": True},
        ],
    }
    mock_onnx = {
        "available": True,
        "version": "1.22.0",
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    }

    plan = hardware.execution_plan(mock_gpus, mock_torch, mock_onnx, disabled_gpus=["cuda:0"], allow_cpu=False)
    assert plan["torch_device"] == "cuda:1"
    assert plan["enabled_gpus"] == ["cuda:1"]
    assert plan["disabled_gpus"] == ["cuda:0"]
    assert plan["backend_order"] == ["torch-cuda", "onnx-cuda"]
    assert plan["warnings"] == []


def test_execution_plan_cpu_disabled_by_default_and_opt_in() -> None:
    mock_torch = {"available": True, "version": "2.11.0+cpu", "cuda_available": False, "devices": []}
    mock_onnx = {"available": True, "version": "1.22.0", "providers": ["CPUExecutionProvider"]}

    plan_default = hardware.execution_plan([], mock_torch, mock_onnx, allow_cpu=False)
    assert plan_default["backend_order"] == []
    assert plan_default["torch_device"] is None
    assert plan_default["allow_cpu"] is False

    plan_cpu = hardware.execution_plan([], mock_torch, mock_onnx, allow_cpu=True)
    assert plan_cpu["backend_order"] == ["onnx-cpu", "torch-cpu"]
    assert plan_cpu["torch_device"] == "cpu"
    assert plan_cpu["onnx_providers"] == ["CPUExecutionProvider"]
    assert plan_cpu["warnings"] == []


def test_execution_plan_warns_when_nvidia_present_but_cpu_wheels_installed() -> None:
    mock_gpus = [{"id": "cuda:0", "name": "NVIDIA RTX", "pcie": {"gen": 4.0, "width": 16.0}}]
    mock_torch = {"available": True, "cuda_available": False, "devices": []}
    mock_onnx = {"available": True, "providers": ["CPUExecutionProvider"]}

    plan = hardware.execution_plan(mock_gpus, mock_torch, mock_onnx)
    assert any("repair.sh torch" in w for w in plan["warnings"])
    assert any("repair.sh onnx" in w for w in plan["warnings"])


def test_live_hardware_detect_and_cpu_benchmark() -> None:
    det = hardware.detect()
    assert "system" in det and "gpus" in det and "plan" in det and "benchmarks" in det
    if det["gpus"]:
        assert det["torch"]["cuda_available"] is True
        assert "CUDAExecutionProvider" in det["onnxruntime"].get("providers", [])
        assert det["plan"]["warnings"] == []

    # Benchmark explicitly targeting CPU
    cpu_bench = hardware.benchmark(device="cpu", size=256, iters=2)
    assert cpu_bench["device"] == "cpu"
    assert cpu_bench["fp32"] is not None and cpu_bench["fp32"] > 0
