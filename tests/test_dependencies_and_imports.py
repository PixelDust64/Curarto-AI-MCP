"""Unit tests verifying installed dependencies, native shared libraries, and runtime APIs."""
from __future__ import annotations

import importlib
import importlib.metadata as md
import io
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.mark.parametrize(
    "module_name",
    [
        "fastapi",
        "uvicorn",
        "pydantic",
        "python_multipart",
        "orjson",
        "httpx",
        "requests",
        "tqdm",
        "yaml",
        "PIL",
        "numpy",
        "cv2",
        "imageio",
        "imageio_ffmpeg",
        "pyarrow",
        "pandas",
    ],
)
def test_core_and_media_imports(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_pillow_webp_and_opencv_pipeline() -> None:
    import cv2

    arr = np.zeros((64, 96, 3), dtype=np.uint8)
    arr[:, :, 1] = 180
    resized = cv2.resize(arr, (48, 32))
    assert resized.shape == (32, 48, 3)

    buf = io.BytesIO()
    Image.fromarray(resized).save(buf, format="WEBP", quality=80)
    buf.seek(0)
    with Image.open(buf) as decoded:
        assert decoded.size == (48, 32)


def test_scrapers_and_browser_dependencies() -> None:
    import gallery_dl
    from gallery_dl import extractor
    import yt_dlp

    assert getattr(gallery_dl, "__version__", None)
    assert getattr(yt_dlp.version, "__version__", None)

    if importlib.util.find_spec("selenium") is not None:
        import selenium

        assert getattr(selenium, "__version__", None)

    ex = extractor.find("https://x.com/example_artist/status/1234567890")
    assert ex is not None and ex.category == "twitter"

    root = Path(__file__).resolve().parents[1]
    local_gecko = root / "workspace" / "tools" / "bin" / ("geckodriver.exe" if os.name == "nt" else "geckodriver")
    assert local_gecko.exists() or shutil.which("geckodriver") is not None or Path("/snap/bin/geckodriver").exists()


def test_pytorch_and_device_compute() -> None:
    import torch
    import torchaudio
    import torchvision

    assert torch.__version__
    assert torchvision.__version__
    assert torchaudio.__version__

    has_nvsmi = shutil.which("nvidia-smi") is not None
    if has_nvsmi:
        assert torch.cuda.is_available() is True
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    a = torch.ones((32, 32), device=device, dtype=torch.float32)
    b = torch.ones((32, 32), device=device, dtype=torch.float32)
    c = a @ b
    assert float(c[0, 0].item()) == 32.0


def test_onnxruntime_single_distribution_and_providers() -> None:
    """Ensures CPU `onnxruntime` and `onnxruntime-gpu` never conflict in the same env."""
    import onnxruntime as ort

    cpu_dist = None
    gpu_dist = None
    try:
        cpu_dist = md.version("onnxruntime")
    except md.PackageNotFoundError:
        pass
    try:
        gpu_dist = md.version("onnxruntime-gpu")
    except md.PackageNotFoundError:
        pass

    assert not (cpu_dist and gpu_dist), (
        f"Conflicting ONNX distributions installed simultaneously: onnxruntime={cpu_dist}, onnxruntime-gpu={gpu_dist}"
    )
    assert (cpu_dist or gpu_dist), "Neither onnxruntime-gpu nor onnxruntime is installed"

    preload_fn = getattr(ort, "preload_dlls", None)
    if callable(preload_fn):
        preload_fn(cuda=True, cudnn=True, msvc=True)

    assert callable(getattr(ort, "InferenceSession", None))
    providers = ort.get_available_providers()
    assert "CPUExecutionProvider" in providers
    if shutil.which("nvidia-smi") is not None:
        assert gpu_dist is not None
        assert "CUDAExecutionProvider" in providers


def test_hydra_35_pyvips_and_libvips_native_runtime() -> None:
    import cffi
    import einops
    import pyvips
    import safetensors
    import timm

    assert cffi.__version__
    assert einops.__version__
    assert safetensors.__version__
    assert timm.__version__

    # Exercises native libvips shared library bindings
    img = (pyvips.Image.black(16, 16, bands=3) + 128).cast("uchar")
    mem = img.write_to_memory()
    assert len(mem) == 16 * 16 * 3


@pytest.mark.parametrize(
    "module_name",
    [
        "transformers",
        "huggingface_hub",
        "accelerate",
        "sentencepiece",
        "open_clip",
        "faiss",
        "imagehash",
        "ultralytics",
        "pycocotools",
        "segment_anything",
        "segment_anything_hq",
        "spandrel",
        "mediapipe",
        "rapidocr",
        "mcp",
        "fastmcp",
    ],
)
def test_ml_vision_segmentation_and_mcp_imports(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_faiss_vector_search_and_imagehash_functional() -> None:
    import faiss
    import imagehash

    dim = 16
    index = faiss.IndexFlatIP(dim)
    vecs = np.eye(4, dim, dtype=np.float32)
    index.add(vecs)
    scores, ids = index.search(vecs[:1], k=2)
    assert int(ids[0, 0]) == 0
    assert float(scores[0, 0]) == pytest.approx(1.0)

    im1 = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    im2 = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    assert (imagehash.phash(im1) - imagehash.phash(im2)) == 0
