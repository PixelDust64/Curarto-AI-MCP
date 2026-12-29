#!/usr/bin/env python3
"""Unified environment bootstrapper, dependency installer, and runtime repair tool for curator.

Consolidates all Dataset-Curation-Tool install_* and repair_* scripts into one hardware-aware engine:
  - core: FastAPI, Uvicorn, Pydantic, Pillow, NumPy, OpenCV, ImageIO/FFmpeg, PyArrow, Pandas, HTTPX, Requests
  - scrapers: gallery-dl (Codeberg/PyPI), yt-dlp, Selenium + automatic Geckodriver binary setup
  - torch: PyTorch + Torchvision + Torchaudio (CUDA 12.8 on NVIDIA GPUs, CPU fallback otherwise)
  - models: Transformers, HuggingFace Hub, Accelerate, Timm, Safetensors, SentencePiece, Einops, OpenCLIP, FAISS, ImageHash
  - hydra: RedRocket Hydra 3.5 runtime (pyvips[binary], pyvips-binary, cffi + libvips shared-lib verification)
  - vision: Ultralytics (YOLO detect/seg/pose), PyCOCOTools, Segment Anything (SAM + SAM-HQ), MediaPipe, RapidOCR, Spandrel
  - onnx: Clean ONNX Runtime setup (onnxruntime-gpu[cuda,cudnn]>=1.21,<1.23 on NVIDIA with preload_dlls check, CPU fallback otherwise; removes conflicting distributions)
  - db: SQLite PRAGMA integrity_check + automatic corrupt-DB quarantine
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STAMP_FILE = ROOT / ".venv" / ".curator_bootstrap_complete.json"

CORE_PACKAGES = [
    "fastapi>=0.110",
    "uvicorn[standard]>=0.27",
    "pydantic>=2.6",
    "python-multipart>=0.0.9",
    "orjson>=3.10",
    "httpx>=0.27",
    "requests>=2.31",
    "tqdm>=4.66",
    "PyYAML>=6.0",
    "pillow>=10.0",
    "numpy>=1.26,<2.3",
    "opencv-python-headless>=4.9",
    "imageio>=2.34",
    "imageio-ffmpeg>=0.5",
    "pyarrow>=16.0",
    "pandas>=2.2",
]

SCRAPER_PACKAGES = [
    "gallery-dl",
    "yt-dlp",
]

OPTIONAL_BROWSER = ["selenium>=4.20"]

MODEL_PACKAGES = [
    "transformers>=4.57",
    "huggingface_hub>=0.23",
    "accelerate>=0.30",
    "timm>=1.0.16",
    "safetensors>=0.4",
    "sentencepiece>=0.2",
    "einops>=0.7",
    "open_clip_torch>=2.24",
    "faiss-cpu>=1.8",
    "imagehash>=4.3",
    "soundfile>=0.12",
]

HYDRA_PACKAGES = [
    "pyvips[binary]>=3.0.0",
    "pyvips-binary>=8.16.0",
    "cffi>=1.17.1",
]

VISION_PACKAGES = [
    "ultralytics>=8.3",
    "pycocotools>=2.0",
    "segment-anything-hq>=0.3",
    "git+https://github.com/facebookresearch/segment-anything.git",
    "spandrel>=0.4.0",
    # RapidOCR dependencies without forcing CPU onnxruntime over onnxruntime-gpu
    "rapidocr>=3.0.0",
]

OPTIONAL_MEDIAPIPE = ["mediapipe>=0.10.14"]
OPTIONAL_MCP = ["mcp>=1.11.0", "fastmcp>=2.0.0", "websockets>=12.0"]

ORT_GPU_SPEC = "onnxruntime-gpu[cuda,cudnn]>=1.21,<1.23"
ORT_CPU_SPEC = "onnxruntime>=1.21"


def log(msg: str) -> None:
    print(f"[curator-bootstrap] {msg}", flush=True)


def has_nvidia_gpu() -> bool:
    mode = os.environ.get("CURATOR_INSTALL_TORCH", "auto").strip().lower()
    if mode == "cpu":
        return False
    if mode in ("cu128", "cu130"):
        return True
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def _find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    local_uv = Path.home() / ".local" / "bin" / "uv"
    return str(local_uv) if local_uv.exists() else None


def pip_install(specs: list[str], *, extra_args: list[str] | None = None, check: bool = True) -> int:
    extra = extra_args or []
    uv = _find_uv()
    if uv and os.environ.get("CURATOR_USE_PIP") != "1":
        cmd = [uv, "pip", "install", "--python", sys.executable, *extra, *specs]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *extra, *specs]
    log("$ " + " ".join(cmd))
    proc = subprocess.run(cmd)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Package installation failed (exit {proc.returncode}): {' '.join(specs)}")
    return proc.returncode


def pip_uninstall(pkgs: list[str]) -> None:
    uv = _find_uv()
    if uv and os.environ.get("CURATOR_USE_PIP") != "1":
        cmd = [uv, "pip", "uninstall", "--python", sys.executable, *pkgs]
    else:
        cmd = [sys.executable, "-m", "pip", "uninstall", "-y", *pkgs]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def dist_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def module_exists(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


# ---- Checks ----------------------------------------------------------------

def check_torch_ok(expect_cuda: bool) -> tuple[bool, dict[str, Any]]:
    code = (
        "import json, torch; "
        "print(json.dumps({'version': torch.__version__, 'cuda': torch.version.cuda, "
        "'cuda_available': bool(torch.cuda.is_available()), "
        "'count': torch.cuda.device_count() if torch.cuda.is_available() else 0}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        return False, {"error": proc.stderr.strip()[:240]}
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if expect_cuda and not info.get("cuda_available"):
        return False, info
    return True, info


def check_onnx_ok(expect_gpu: bool) -> tuple[bool, dict[str, Any]]:
    code = r"""
import importlib, importlib.metadata as md, json
dists = {}
for n in ("onnxruntime", "onnxruntime-gpu"):
    try: dists[n] = md.version(n)
    except Exception: dists[n] = None
try:
    ort = importlib.import_module("onnxruntime")
    preload_ok = None
    if callable(getattr(ort, "preload_dlls", None)):
        try:
            ort.preload_dlls(cuda=True, cudnn=True, msvc=True)
            preload_ok = True
        except Exception as e:
            preload_ok = str(e)[:180]
    providers = list(ort.get_available_providers())
    ok = callable(getattr(ort, "InferenceSession", None))
    print(json.dumps({"ok": ok, "version": getattr(ort, "__version__", None), "providers": providers, "dists": dists, "preload": preload_ok}))
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e)[:240], "dists": dists, "providers": []}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        return False, {"error": proc.stderr.strip()[:240]}
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if not info.get("ok"):
        return False, info
    dists = info.get("dists") or {}
    if expect_gpu:
        if not dists.get("onnxruntime-gpu") or dists.get("onnxruntime"):
            return False, info
    else:
        if not (dists.get("onnxruntime") or dists.get("onnxruntime-gpu")):
            return False, info
    return True, info


def check_hydra_pyvips_ok() -> tuple[bool, str]:
    code = (
        "import pyvips; "
        "im = pyvips.Image.black(8, 8); "
        "print(f'pyvips {pyvips.__version__} (libvips {pyvips.version(0)}.{pyvips.version(1)}.{pyvips.version(2)})')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode == 0:
        return True, proc.stdout.strip()
    return False, (proc.stderr or proc.stdout).strip()[-240:]


def inspect_environment() -> dict[str, Any]:
    """Fast non-destructive status report of all dependency stacks (used by startup & UI)."""
    nvidia = has_nvidia_gpu()
    core_mods = ["fastapi", "uvicorn", "pydantic", "PIL", "numpy", "cv2", "pyarrow", "pandas", "imageio"]
    scrapers_mods = ["gallery_dl", "yt_dlp"]
    models_mods = ["transformers", "huggingface_hub", "accelerate", "timm", "safetensors", "open_clip", "faiss", "imagehash"]
    vision_mods = ["ultralytics", "pycocotools", "segment_anything", "spandrel"]

    core_missing = [m for m in core_mods if not module_exists(m)]
    scrapers_missing = [m for m in scrapers_mods if not module_exists(m)]
    models_missing = [m for m in models_mods if not module_exists(m)]
    vision_missing = [m for m in vision_mods if not module_exists(m)]

    torch_ok, torch_meta = check_torch_ok(expect_cuda=nvidia)
    onnx_ok, onnx_meta = check_onnx_ok(expect_gpu=nvidia)
    hydra_ok, hydra_msg = check_hydra_pyvips_ok()

    gecko_bin = ROOT / "workspace" / "tools" / "bin" / ("geckodriver.exe" if os.name == "nt" else "geckodriver")
    gecko_ok = gecko_bin.exists() or shutil.which("geckodriver") is not None or Path("/snap/bin/geckodriver").exists()

    groups = {
        "core": {"ok": not core_missing, "missing": core_missing},
        "scrapers": {"ok": not scrapers_missing, "missing": scrapers_missing, "geckodriver": gecko_ok},
        "torch": {"ok": torch_ok, **torch_meta},
        "models": {"ok": not models_missing, "missing": models_missing},
        "hydra_runtime": {"ok": hydra_ok, "detail": hydra_msg},
        "vision_annotation": {
            "ok": not vision_missing,
            "missing": vision_missing,
            "mediapipe": module_exists("mediapipe"),
            "rapidocr": module_exists("rapidocr"),
        },
        "onnxruntime": {"ok": onnx_ok, **onnx_meta},
    }
    all_ready = all(g["ok"] for g in groups.values())
    return {"ready": all_ready, "nvidia_detected": nvidia, "groups": groups}


# ---- Install & Repair Steps ------------------------------------------------

def install_torch(force: bool = False) -> None:
    nvidia = has_nvidia_gpu()
    mode = os.environ.get("CURATOR_INSTALL_TORCH", "auto").strip().lower()
    if mode == "skip":
        log("Skipping PyTorch (CURATOR_INSTALL_TORCH=skip)")
        return
    if not force:
        ok, info = check_torch_ok(expect_cuda=nvidia)
        if ok:
            log(f"PyTorch already healthy: {info}")
            return

    index_tag = "cu130" if mode == "cu130" else ("cu128" if nvidia else "cpu")
    index_url = f"https://download.pytorch.org/whl/{index_tag}"
    log(f"Installing PyTorch + Torchvision + Torchaudio ({index_tag})...")
    pip_uninstall(["torch", "torchvision", "torchaudio"])
    pip_install(["torch", "torchvision", "torchaudio"], extra_args=["--index-url", index_url])
    ok, info = check_torch_ok(expect_cuda=nvidia)
    log(f"PyTorch check: ok={ok} {info}")


def repair_onnxruntime(force: bool = False) -> None:
    nvidia = has_nvidia_gpu()
    if not force:
        ok, info = check_onnx_ok(expect_gpu=nvidia)
        if ok:
            log(f"ONNX Runtime already healthy: {info.get('version')} {info.get('providers')}")
            return

    log(f"Configuring clean ONNX Runtime ({'GPU CUDA+cuDNN' if nvidia else 'CPU'})...")
    pip_uninstall(["onnxruntime", "onnxruntime-gpu"])
    spec = ORT_GPU_SPEC if nvidia else ORT_CPU_SPEC
    rc = pip_install([spec], check=False)
    if rc != 0 and nvidia:
        log("Falling back to unpinned onnxruntime-gpu...")
        pip_install(["onnxruntime-gpu"], check=False)
    ok, info = check_onnx_ok(expect_gpu=nvidia)
    log(f"ONNX Runtime check: ok={ok} {info}")


def repair_hydra_runtime() -> None:
    ok, msg = check_hydra_pyvips_ok()
    if ok:
        log(f"Hydra pyvips runtime already healthy: {msg}")
        return
    log("Installing RedRocket Hydra 3.5 pyvips/libvips runtime...")
    pip_install(HYDRA_PACKAGES, check=False)
    ok, msg = check_hydra_pyvips_ok()
    log(f"Hydra runtime check: ok={ok} ({msg})")


def ensure_geckodriver() -> None:
    target_dir = ROOT / "workspace" / "tools" / "bin"
    target_dir.mkdir(parents=True, exist_ok=True)
    bin_path = target_dir / "geckodriver"
    if bin_path.exists():
        log(f"Standalone Geckodriver ready: {bin_path}")
        return
    if platform.system().lower() != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        return
    try:
        log("Downloading latest Geckodriver (Linux x86_64) into workspace/tools/bin/...")
        req = urllib.request.Request(
            "https://api.github.com/repos/mozilla/geckodriver/releases/latest",
            headers={"User-Agent": "curator-bootstrap"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        asset_url = next(
            (a["browser_download_url"] for a in rel.get("assets", [])
             if a["name"].endswith("linux64.tar.gz") and not a["name"].endswith(".asc")),
            None,
        )
        if not asset_url:
            return
        tar_tmp = target_dir / "geckodriver.tar.gz"
        urllib.request.urlretrieve(asset_url, tar_tmp)
        with tarfile.open(tar_tmp, "r:gz") as tf:
            tf.extract("geckodriver", path=target_dir)
        tar_tmp.unlink(missing_ok=True)
        os.chmod(bin_path, 0o755)
        log(f"Geckodriver installed at {bin_path}")
    except Exception as exc:
        log(f"[WARN] Optional Geckodriver download skipped: {exc}")


def repair_database(db_path: Path | None = None) -> dict[str, Any]:
    target = db_path or (ROOT / "workspace" / "db" / "curator.db")
    if not target.exists():
        return {"ok": True, "status": "not_created_yet", "path": str(target)}
    try:
        conn = sqlite3.connect(target, timeout=15.0)
        try:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            status = str(row[0] if row else "")
            if status.lower() == "ok":
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                return {"ok": True, "status": "ok", "path": str(target)}
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        status = str(exc)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    qdir = target.parent / "corrupt_databases" / stamp
    qdir.mkdir(parents=True, exist_ok=True)
    moved = []
    for suf in ("", "-wal", "-shm"):
        p = Path(str(target) + suf)
        if p.exists():
            dst = qdir / p.name
            shutil.move(str(p), str(dst))
            moved.append(str(dst))
    (qdir / "manifest.json").write_text(
        json.dumps({"quarantined_at": stamp, "reason": status, "moved": moved}, indent=2),
        encoding="utf-8",
    )
    log(f"[WARN] Corrupt SQLite DB quarantined at {qdir}")
    return {"ok": False, "quarantined_to": str(qdir), "reason": status}


def install_all(*, include_mcp: bool = True) -> dict[str, Any]:
    log("Step 1/7: Core server, tabular & media packages...")
    pip_install(CORE_PACKAGES)
    pip_install(["-e", str(ROOT)], extra_args=["--no-deps"])

    log("Step 2/7: Scrapers (gallery-dl, yt-dlp) + Geckodriver...")
    pip_install(SCRAPER_PACKAGES)
    ensure_geckodriver()

    log("Step 3/7: Hardware-matched PyTorch (CUDA on NVIDIA, CPU fallback)...")
    install_torch(force=False)

    log("Step 4/7: HuggingFace, SigLIP/OpenCLIP, Timm, Safetensors & FAISS...")
    pip_install(MODEL_PACKAGES)

    log("Step 5/7: RedRocket Hydra 3.5 runtime (pyvips / libvips)...")
    repair_hydra_runtime()

    log("Step 6/7: Vision, YOLO, SAM, SAM-HQ, Spandrel, OCR & MediaPipe...")
    pip_install(VISION_PACKAGES)
    pip_install(OPTIONAL_MEDIAPIPE, check=False)
    if include_mcp:
        pip_install(OPTIONAL_MCP, check=False)

    log("Step 7/7: Finalizing clean ONNX Runtime (ensuring GPU wheel is not shadowed by CPU wheel)...")
    repair_onnxruntime(force=False)

    report = inspect_environment()
    STAMP_FILE.parent.mkdir(parents=True, exist_ok=True)
    STAMP_FILE.write_text(
        json.dumps({"completed_at": datetime.now(timezone.utc).isoformat(), "report": report}, indent=2),
        encoding="utf-8",
    )
    return report


def ensure_ready() -> dict[str, Any]:
    """Called automatically by run.sh on startup: installs missing stacks if environment is incomplete."""
    repair_database()
    if STAMP_FILE.exists():
        try:
            data = json.loads(STAMP_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("report", {}).get("ready"):
                return {"ready": True, "cached": True}
        except Exception:
            pass
    log("Verifying environment readiness...")
    report = inspect_environment()
    if report["ready"]:
        return report
    missing_groups = [k for k, v in report["groups"].items() if not v.get("ok")]
    log(f"Incomplete environment detected ({', '.join(missing_groups)}). Running full bootstrap...")
    return install_all()


def main() -> int:
    ap = argparse.ArgumentParser(description="curator unified dependency installer & runtime repair")
    ap.add_argument("action", nargs="?", default="install",
                    choices=["install", "ensure", "status", "repair-all", "repair-torch", "repair-onnx", "repair-hydra", "repair-db", "repair-scrapers"])
    args = ap.parse_args()

    if args.action == "status":
        print(json.dumps(inspect_environment(), indent=2))
        return 0
    if args.action == "ensure":
        rep = ensure_ready()
        print(json.dumps({"ready": rep["ready"]}, indent=2))
        return 0
    if args.action == "install":
        rep = install_all()
        print(json.dumps(rep, indent=2))
        return 0
    if args.action == "repair-torch":
        install_torch(force=True)
        return 0
    if args.action == "repair-onnx":
        repair_onnxruntime(force=True)
        return 0
    if args.action == "repair-hydra":
        repair_hydra_runtime()
        return 0
    if args.action == "repair-db":
        print(json.dumps(repair_database(), indent=2))
        return 0
    if args.action == "repair-scrapers":
        pip_install(SCRAPER_PACKAGES, extra_args=["--upgrade"])
        ensure_geckodriver()
        return 0
    if args.action == "repair-all":
        print(json.dumps(repair_database(), indent=2))
        install_torch(force=False)
        repair_hydra_runtime()
        repair_onnxruntime(force=False)
        print(json.dumps(inspect_environment(), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
