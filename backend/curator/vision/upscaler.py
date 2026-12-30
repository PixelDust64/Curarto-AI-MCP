"""Modular Image Upscaler Service (starting with AMD FidelityFX Super Resolution 1.0 CAS).

Designed as an extensible registry (`UpscalerService`) so future upscalers (e.g. Real-ESRGAN,
SwinIR, HAT) can plug into the exact same REST (`/api/upscale`), CLI (`curator upscale`),
and MCP (`curator_upscale_image`) interface.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance

from ..concurrency import InterprocessFileLock
from ..config import ROOT
from ..workspace import Workspace

FSR_REPO_REL = Path("tools") / "sd-webui-fsr-integration-for-neo"
FSR_EXE_REL = FSR_REPO_REL / "FidelityFX-CLI" / "FidelityFX_CLI.exe"
FSR_CLI_URL = "https://github.com/GPUOpen-Effects/FidelityFX-CLI/releases/download/v1.0.3/FidelityFX-CLI-v1.0.3.zip"
FSR_CLI_SHA256 = "d280f245730c6d163c0e072a881ed4933b32e67b9de5494650119afa9649ea11"
FSR_SHADER_REL = Path("tools") / "shaders" / "FSR.glsl"
_FSR_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_VULKAN_PLACEBO_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def enumerate_vulkan_devices() -> list[dict[str, Any]]:
    """Enumerate physical Vulkan devices via libvulkan/vulkan-1 using ctypes (no extra deps)."""
    import ctypes

    lib_names = ("vulkan-1.dll",) if os.name == "nt" else ("libvulkan.so.1", "libvulkan.so")
    lib = None
    for name in lib_names:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        return []

    class _VkAppInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("pApplicationName", ctypes.c_char_p),
            ("applicationVersion", ctypes.c_uint32),
            ("pEngineName", ctypes.c_char_p),
            ("engineVersion", ctypes.c_uint32),
            ("apiVersion", ctypes.c_uint32),
        ]

    class _VkInstInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("flags", ctypes.c_uint32),
            ("pApplicationInfo", ctypes.POINTER(_VkAppInfo)),
            ("enabledLayerCount", ctypes.c_uint32),
            ("ppEnabledLayerNames", ctypes.c_void_p),
            ("enabledExtensionCount", ctypes.c_uint32),
            ("ppEnabledExtensionNames", ctypes.c_void_p),
        ]

    try:
        lib.vkCreateInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.vkCreateInstance.restype = ctypes.c_int32
        lib.vkEnumeratePhysicalDevices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        lib.vkEnumeratePhysicalDevices.restype = ctypes.c_int32
        lib.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.vkGetPhysicalDeviceProperties.restype = None
        lib.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except AttributeError:
        return []

    app_info = _VkAppInfo(0, None, b"curator", 1, b"curator", 1, (1 << 22) | (2 << 12))
    inst_info = _VkInstInfo(1, None, 0, ctypes.pointer(app_info), 0, None, 0, None)
    inst = ctypes.c_void_p()
    if lib.vkCreateInstance(ctypes.byref(inst_info), None, ctypes.byref(inst)) != 0:
        return []

    devices: list[dict[str, Any]] = []
    dtype_map = {0: "OTHER", 1: "INTEGRATED_GPU", 2: "DISCRETE_GPU", 3: "VIRTUAL_GPU", 4: "CPU"}
    try:
        cnt = ctypes.c_uint32(0)
        if lib.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), None) != 0 or cnt.value == 0:
            return []
        devs = (ctypes.c_void_p * cnt.value)()
        if lib.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), devs) != 0:
            return []
        buf = ctypes.create_string_buffer(4096)
        for i in range(cnt.value):
            ctypes.memset(buf, 0, 4096)
            lib.vkGetPhysicalDeviceProperties(devs[i], buf)
            raw = buf.raw
            api = int.from_bytes(raw[0:4], "little")
            vid = int.from_bytes(raw[8:12], "little")
            did = int.from_bytes(raw[12:16], "little")
            dtype = int.from_bytes(raw[16:20], "little")
            name = raw[20:276].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            maj, min_, pat = api >> 22, (api >> 12) & 0x3FF, api & 0xFFF
            devices.append({
                "index": i,
                "name": name,
                "type": dtype_map.get(dtype, str(dtype)),
                "vendor_id": f"0x{vid:04x}",
                "device_id": f"0x{did:04x}",
                "api_version": f"{maj}.{min_}.{pat}",
            })
    finally:
        lib.vkDestroyInstance(inst, None)
    return devices


def select_best_vulkan_device(devices: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer DISCRETE_GPU, then INTEGRATED_GPU, then VIRTUAL_GPU; skip software CPU (llvmpipe)."""
    priority = {"DISCRETE_GPU": 0, "INTEGRATED_GPU": 1, "VIRTUAL_GPU": 2}
    gpu_candidates = [d for d in devices if d.get("type") in priority]
    if not gpu_candidates:
        return None
    gpu_candidates.sort(key=lambda d: (priority[d["type"]], int(d.get("index", 0))))
    return gpu_candidates[0]


def detect_vulkan_placebo_runtime(ws: Workspace, *, force_refresh: bool = False) -> dict[str, Any]:
    """Detect FFmpeg + libplacebo filter + hardware Vulkan GPU (cross-vendor, headless/RDP-safe)."""
    local_ff = ws.p("tools", "ffmpeg", "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    ffmpeg_bin = str(local_ff) if local_ff.is_file() else (shutil.which("ffmpeg") or "")
    shader_path = ws.p(*FSR_SHADER_REL.parts)
    cache_key = f"{ffmpeg_bin}|{shader_path.is_file()}"
    cached = _VULKAN_PLACEBO_CACHE.get(cache_key)
    if not force_refresh and cached and (time.monotonic() - cached[0]) < 300.0:
        return dict(cached[1])

    devices = enumerate_vulkan_devices()
    selected = select_best_vulkan_device(devices)
    has_placebo = False
    diag = ""
    if not ffmpeg_bin:
        diag = "ffmpeg not found in PATH or workspace/tools/ffmpeg"
    else:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            combined = f"{proc.stdout}\n{proc.stderr}".lower()
            has_placebo = "libplacebo" in combined
            if not has_placebo:
                diag = "ffmpeg found but built without --enable-libplacebo"
        except Exception as exc:
            diag = f"ffmpeg probe failed: {exc}"[:240]

    if has_placebo and selected is None:
        diag = "No hardware Vulkan GPU found (only software/CPU or missing libvulkan)"

    ready = bool(ffmpeg_bin and has_placebo and selected is not None)
    result = {
        "engine": "fsr-vulkan-placebo",
        "ffmpeg_path": ffmpeg_bin,
        "ffmpeg_installed": bool(ffmpeg_bin),
        "libplacebo_filter": has_placebo,
        "vulkan_devices": devices,
        "selected_device": selected,
        "shader_path": str(shader_path),
        "shader_exists": shader_path.is_file(),
        "requires_wine": False,
        "requires_d3d11": False,
        "ready": ready,
        "fallback_recommended": not ready,
        "diagnostic": "" if ready else diag,
    }
    _VULKAN_PLACEBO_CACHE[cache_key] = (time.monotonic(), result)
    return dict(result)


def install_fsr_cli(ws: Workspace, *, url: str = FSR_CLI_URL) -> dict[str, Any]:
    """Transactionally download and extract FidelityFX-CLI v1.0.3 (`FidelityFX_CLI.exe`) into workspace/tools."""
    import hashlib
    import uuid
    import zipfile
    import httpx

    base = ws.p(*FSR_REPO_REL.parts)
    cli_dir = base / "FidelityFX-CLI"
    lock_path = ws.p("state", "locks", "fsr_install.lock")
    base.mkdir(parents=True, exist_ok=True)

    with InterprocessFileLock(lock_path, timeout=90.0):
        stage_id = uuid.uuid4().hex[:8]
        tmp_zip = base / f".FidelityFX-CLI.{stage_id}.zip.tmp"
        stage_dir = base / f".FidelityFX-CLI.{stage_id}.stage"
        backup_dir = base / f".FidelityFX-CLI.{stage_id}.bak"
        try:
            with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
                tmp_zip.write_bytes(resp.content)

            sha = hashlib.sha256(tmp_zip.read_bytes()).hexdigest()
            if url == FSR_CLI_URL and sha != FSR_CLI_SHA256:
                raise ValueError(f"Checksum mismatch for FidelityFX-CLI.zip: {sha}")

            stage_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                for member in zf.namelist():
                    # Guard against Zip Slip path traversal
                    dest = (stage_dir / member).resolve()
                    dest.relative_to(stage_dir.resolve())
                zf.extractall(stage_dir)

            if not (stage_dir / "FidelityFX_CLI.exe").is_file():
                raise ValueError("Extracted archive does not contain FidelityFX_CLI.exe")

            # Transactional directory swap
            if cli_dir.exists():
                cli_dir.rename(backup_dir)
            try:
                stage_dir.rename(cli_dir)
            except Exception:
                if backup_dir.exists() and not cli_dir.exists():
                    backup_dir.rename(cli_dir)
                raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)

            _FSR_PROBE_CACHE.clear()
        finally:
            tmp_zip.unlink(missing_ok=True)
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    rt = detect_fsr_runtime(ws, probe=True)
    return {"ok": rt["exe_exists"], "sha256": sha, **rt}


def probe_fsr_wine_runtime(ws: Workspace, exe_path: Path, wine_bin: str, *, timeout: float = 25.0) -> dict[str, Any]:
    """Run a fast real check of `FidelityFX_CLI.exe` under Wine (cached for 5 minutes)."""
    cache_key = f"{exe_path}|{wine_bin}"
    cached = _FSR_PROBE_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < 300.0:
        return dict(cached[1])

    lock_path = ws.p("state", "locks", "wineprefix.lock")
    wprefix = ws.p("tools", "wineprefix")
    wprefix.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("WINEPREFIX", str(wprefix))
    env.setdefault("WINEDEBUG", "-all")

    result: dict[str, Any]
    try:
        with InterprocessFileLock(lock_path, timeout=min(30.0, timeout)):
            # FidelityFX_CLI.exe prints usage syntax when invoked with no arguments (it rejects '-help')
            proc = subprocess.run(
                [wine_bin, str(exe_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        lower = combined.lower()
        # FidelityFX_CLI prints usage text even on non-zero exit for -help; D3D11/nodrv errors indicate broken headless Wine
        headless_err = any(
            tok in lower
            for tok in ("d3d11createdevice", "nodrv_createwindow", "display", "without-x", "err:module")
        )
        ok = (not headless_err) and ("fidelityfx" in lower or "scale" in lower or proc.returncode == 0)
        result = {
            "runtime_verified": ok,
            "fallback_recommended": not ok,
            "diagnostic": "" if ok else (combined[-240:] or f"Wine probe exited with code {proc.returncode}"),
        }
    except Exception as exc:
        result = {
            "runtime_verified": False,
            "fallback_recommended": True,
            "diagnostic": str(exc)[:240],
        }
    _FSR_PROBE_CACHE[cache_key] = (time.monotonic(), result)
    return dict(result)


def detect_fsr_runtime(ws: Workspace, *, probe: bool = False) -> dict[str, Any]:
    """Check availability (and optionally real Wine execution) of `FidelityFX_CLI.exe`."""
    exe_path = ws.p(*FSR_EXE_REL.parts)
    if not exe_path.is_file():
        alt = ROOT / "workspace" / FSR_EXE_REL
        if alt.is_file():
            exe_path = alt

    wine_bin = shutil.which("wine") or shutil.which("wine64")
    is_windows = os.name == "nt"
    runtime_ready = exe_path.is_file() and (is_windows or bool(wine_bin))
    probe_meta: dict[str, Any] = {
        "runtime_verified": True if (is_windows and runtime_ready) else None,
        "fallback_recommended": False,
        "diagnostic": "",
    }
    if probe and runtime_ready and not is_windows and wine_bin:
        probe_meta = probe_fsr_wine_runtime(ws, exe_path, wine_bin)

    return {
        "engine": "fsr-1.0",
        "exe_path": str(exe_path),
        "exe_exists": exe_path.is_file(),
        "wine_required": not is_windows,
        "wine_path": wine_bin or "",
        "wine_installed": bool(wine_bin) if not is_windows else True,
        "ready": runtime_ready,
        **probe_meta,
    }


def _apply_amd_cas(img_bgr: Any, sharpness: float = 0.85) -> Any:
    """Pure NumPy/OpenCV implementation of AMD FidelityFX CAS (Contrast Adaptive Sharpening)."""
    import cv2
    import numpy as np

    arr = img_bgr.astype(np.float32) / 255.0
    if sharpness <= 0.0:
        return img_bgr
    # 4-neighbor cross filter (a=top, b=left, c=center, d=right, e=bottom)
    pad = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    a = pad[:-2, 1:-1]
    b = pad[1:-1, :-2]
    c = pad[1:-1, 1:-1]
    d = pad[1:-1, 2:]
    e = pad[2:, 1:-1]

    min_rgb = np.minimum(np.minimum(np.minimum(a, b), np.minimum(c, d)), e)
    max_rgb = np.maximum(np.maximum(np.maximum(a, b), np.maximum(c, d)), e)
    # Adaptive weight derived from local contrast
    amp = np.clip(np.minimum(min_rgb, 1.0 - max_rgb) / np.maximum(max_rgb, 1e-5), 0.0, 1.0)
    amp = np.sqrt(amp)
    peak = -1.0 / (8.0 - 3.0 * float(max(0.0, min(1.0, sharpness))))
    w = amp * peak
    out = (c + w * (a + b + d + e)) / (1.0 + 4.0 * w)
    out = np.clip(out, 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8)


class UpscalerService:
    def __init__(self, ws: Workspace):
        self.ws = ws

    def list_engines(self) -> list[dict[str, Any]]:
        vk_placebo = detect_vulkan_placebo_runtime(self.ws)
        fsr = detect_fsr_runtime(self.ws)
        return [
            {
                "id": "fsr-vulkan-placebo",
                "name": "Vulkan + libplacebo FSR Upscaler (Cross-Vendor GPU / Headless-Safe)",
                "scales": [2, 3, 4],
                "supports_custom_size": True,
                "supports_color_boost": True,
                "ready": vk_placebo["ready"],
                "details": vk_placebo,
            },
            {
                "id": "fsr-cas-cpu",
                "name": "AMD FidelityFX CAS + Lanczos4 (Native Cross-Platform)",
                "scales": [2, 3, 4],
                "supports_custom_size": True,
                "supports_color_boost": True,
                "ready": True,
                "details": {"engine": "fsr-cas-cpu", "requires_wine": False, "requires_d3d11": False},
            },
            {
                "id": "fsr-1.0",
                "name": "AMD FidelityFX Super Resolution 1.0 CLI (Wine / D3D11)",
                "scales": [2, 3, 4],
                "supports_custom_size": True,
                "supports_color_boost": True,
                "ready": fsr["ready"],
                "details": fsr,
            },
            {
                "id": "lanczos",
                "name": "Lanczos4 (Pillow/OpenCV Baseline)",
                "scales": [2, 3, 4],
                "supports_custom_size": True,
                "supports_color_boost": False,
                "ready": True,
                "details": {"engine": "lanczos", "requires_wine": False},
            },
            {
                "id": "bicubic",
                "name": "Bicubic (Baseline)",
                "scales": [2, 3, 4],
                "supports_custom_size": True,
                "supports_color_boost": False,
                "ready": True,
                "details": {"engine": "bicubic", "requires_wine": False},
            },
        ]

    def upscale_image(
        self,
        image_path: Path,
        *,
        engine: str = "fsr-1.0",
        scale: float | None = 2.0,
        resize_x: int | None = None,
        resize_y: int | None = None,
        sharpness: float = 1.0,
        color_boost: bool = False,
        output_dir: Path | None = None,
        timeout: int = 120,
        fallback_to_cpu: bool = True,
    ) -> dict[str, Any]:
        """Run non-destructive upscaling into `output_dir` (defaults to `workspace/sandbox/upscaled/`)."""
        supported = ("auto", "fsr-vulkan-placebo", "fsr-1.0", "fsr", "fsr-color", "fsr-cas-cpu", "lanczos", "bicubic")
        if engine not in supported:
            raise ValueError(
                f"Unsupported upscaler engine '{engine}'. Available: ['auto', 'fsr-vulkan-placebo', 'fsr-cas-cpu', 'fsr-1.0', 'lanczos', 'bicubic']"
            )

        if engine == "auto":
            vk_rt = detect_vulkan_placebo_runtime(self.ws)
            engine = "fsr-vulkan-placebo" if vk_rt["ready"] else "fsr-cas-cpu"

        if engine == "fsr-color":
            color_boost = True

        src = Path(image_path)
        if not src.is_file():
            raise FileNotFoundError(f"Input image not found: {src}")

        out_base = output_dir or self.ws.p("sandbox", "upscaled")
        out_base.mkdir(parents=True, exist_ok=True)
        tag_map = {
            "fsr-vulkan-placebo": "fsrvk",
            "fsr-cas-cpu": "fsrcas",
            "fsr-1.0": "fsr",
            "fsr": "fsr",
            "fsr-color": "fsr",
        }
        tag = tag_map.get(engine, engine)
        suffix = f"_{int(resize_x)}x{int(resize_y)}" if (resize_x and resize_y) else f"_{scale:g}x"
        out_file = out_base / f"{src.stem}_{tag}{suffix}.png"

        t0 = time.perf_counter()

        # Cross-vendor GPU path: Vulkan + libplacebo via FFmpeg (NVIDIA / AMD / Intel / headless / RDP)
        if engine == "fsr-vulkan-placebo":
            vk_rt = detect_vulkan_placebo_runtime(self.ws)
            if not vk_rt["ready"]:
                reason = vk_rt.get("diagnostic") or "Vulkan + libplacebo runtime not ready"
                if fallback_to_cpu:
                    fb = self.upscale_image(
                        src,
                        engine="fsr-cas-cpu",
                        scale=scale,
                        resize_x=resize_x,
                        resize_y=resize_y,
                        sharpness=sharpness,
                        color_boost=color_boost,
                        output_dir=out_base,
                        timeout=timeout,
                        fallback_to_cpu=False,
                    )
                    fb["fallback_used"] = True
                    fb["requested_engine"] = "fsr-vulkan-placebo"
                    fb["fallback_reason"] = reason
                    return fb
                raise RuntimeError(f"Vulkan + libplacebo unavailable: {reason}")

            sel_dev = vk_rt["selected_device"]
            dev_idx = int(sel_dev["index"])
            sharp = max(0.0, min(1.0, float(sharpness)))
            try:
                with Image.open(src) as im:
                    orig_w, orig_h = im.size
                if resize_x and resize_y:
                    new_w, new_h = max(1, int(resize_x)), max(1, int(resize_y))
                else:
                    sc = float(scale or 2.0)
                    new_w, new_h = max(1, int(round(orig_w * sc))), max(1, int(round(orig_h * sc)))

                placebo_opts = [
                    f"w={new_w}",
                    f"h={new_h}",
                    "upscaler=ewa_lanczossharp",
                    "format=rgb24",
                ]
                if vk_rt.get("shader_exists"):
                    escaped_shader = vk_rt["shader_path"].replace("\\", "/").replace(":", "\\:")
                    placebo_opts.append(f"custom_shader_path='{escaped_shader}'")
                vf = f"format=rgb24,hwupload,libplacebo={':'.join(placebo_opts)},hwdownload,format=rgb24"

                shader_cache = self.ws.p("state", "shader_cache")
                shader_cache.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env.setdefault("PL_SHADER_CACHE_DIR", str(shader_cache))

                with tempfile.TemporaryDirectory() as td:
                    tmp_out = Path(td) / "vk_out.png"
                    cmd = [
                        vk_rt["ffmpeg_path"],
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-init_hw_device",
                        f"vulkan=vk:{dev_idx}",
                        "-filter_hw_device",
                        "vk",
                        "-i",
                        str(src),
                        "-vf",
                        vf,
                        "-frames:v",
                        "1",
                        str(tmp_out),
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
                    if proc.returncode != 0 or not tmp_out.is_file():
                        err = (proc.stderr or proc.stdout or "ffmpeg libplacebo failed").strip()[-400:]
                        raise RuntimeError(f"Vulkan+libplacebo failed (code={proc.returncode}): {err}")

                    if sharp > 0.0 and not vk_rt.get("shader_exists"):
                        import cv2

                        up_bgr = cv2.imread(str(tmp_out), cv2.IMREAD_COLOR)
                        if up_bgr is None:
                            raise RuntimeError("Failed to decode Vulkan+libplacebo output")
                        up_bgr = _apply_amd_cas(up_bgr, sharpness=sharp)
                        final_img = Image.fromarray(cv2.cvtColor(up_bgr, cv2.COLOR_BGR2RGB))
                    else:
                        with Image.open(tmp_out) as up_im:
                            final_img = up_im.convert("RGB")
                            final_img.load()

                    if color_boost:
                        final_img = ImageEnhance.Color(final_img).enhance(1.05)
                        final_img = ImageEnhance.Contrast(final_img).enhance(1.02)
                    final_w, final_h = final_img.size
                    final_img.save(out_file, format="PNG")
            except Exception as exc:
                if fallback_to_cpu:
                    fb = self.upscale_image(
                        src,
                        engine="fsr-cas-cpu",
                        scale=scale,
                        resize_x=resize_x,
                        resize_y=resize_y,
                        sharpness=sharpness,
                        color_boost=color_boost,
                        output_dir=out_base,
                        timeout=timeout,
                        fallback_to_cpu=False,
                    )
                    fb["fallback_used"] = True
                    fb["requested_engine"] = "fsr-vulkan-placebo"
                    fb["fallback_reason"] = str(exc)[:300]
                    return fb
                raise

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": True,
                "engine": "fsr-vulkan-placebo",
                "vulkan_device": sel_dev,
                "shader_used": bool(vk_rt.get("shader_exists")),
                "input_path": str(src),
                "output_path": str(out_file),
                "orig_size": [orig_w, orig_h],
                "new_size": [final_w, final_h],
                "scale": scale if not (resize_x and resize_y) else None,
                "sharpness": sharp,
                "color_boost": bool(color_boost),
                "latency_ms": latency_ms,
            }

        # Native cross-platform path: fsr-cas-cpu, lanczos, bicubic (no Wine/D3D11 needed)
        if engine in ("fsr-cas-cpu", "lanczos", "bicubic"):
            import cv2

            img_bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Failed to decode image: {src}")
            orig_h, orig_w = img_bgr.shape[:2]
            if resize_x and resize_y:
                new_w, new_h = max(1, int(resize_x)), max(1, int(resize_y))
            else:
                sc = float(scale or 2.0)
                new_w, new_h = max(1, int(round(orig_w * sc))), max(1, int(round(orig_h * sc)))

            interp = cv2.INTER_CUBIC if engine == "bicubic" else cv2.INTER_LANCZOS4
            up_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
            sharp = max(0.0, min(1.0, float(sharpness)))
            if engine == "fsr-cas-cpu":
                up_bgr = _apply_amd_cas(up_bgr, sharpness=sharp)

            final_img = Image.fromarray(cv2.cvtColor(up_bgr, cv2.COLOR_BGR2RGB))
            if color_boost:
                final_img = ImageEnhance.Color(final_img).enhance(1.05)
                final_img = ImageEnhance.Contrast(final_img).enhance(1.02)
            final_img.save(out_file, format="PNG")
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": True,
                "engine": engine,
                "input_path": str(src),
                "output_path": str(out_file),
                "orig_size": [orig_w, orig_h],
                "new_size": [new_w, new_h],
                "scale": scale if not (resize_x and resize_y) else None,
                "sharpness": sharp,
                "color_boost": bool(color_boost),
                "latency_ms": latency_ms,
            }

        rt = detect_fsr_runtime(self.ws)
        if not rt["exe_exists"] or (rt["wine_required"] and not rt["wine_installed"]):
            reason = (
                f"FidelityFX_CLI.exe not found at {rt['exe_path']}"
                if not rt["exe_exists"]
                else "Wine not found in PATH"
            )
            if fallback_to_cpu:
                fb = self.upscale_image(
                    src,
                    engine="fsr-cas-cpu",
                    scale=scale,
                    resize_x=resize_x,
                    resize_y=resize_y,
                    sharpness=sharpness,
                    color_boost=color_boost,
                    output_dir=out_base,
                    timeout=timeout,
                    fallback_to_cpu=False,
                )
                fb["fallback_used"] = True
                fb["requested_engine"] = "fsr-1.0"
                fb["fallback_reason"] = reason
                return fb
            if not rt["exe_exists"]:
                raise FileNotFoundError(
                    f"FidelityFX_CLI.exe not found at {rt['exe_path']}. "
                    "Ensure sd-webui-fsr-integration-for-neo and FidelityFX-CLI v1.0.3 are installed."
                )
            raise RuntimeError(
                "Wine is required to run FidelityFX_CLI.exe on Linux, but 'wine' was not found in PATH. "
                "Install Wine on Rocky Linux or use engine='fsr-cas-cpu'."
            )

        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                tmp_in = td_path / "in.png"
                tmp_out = td_path / "out.png"
                with Image.open(src) as im:
                    orig_w, orig_h = im.size
                    im.convert("RGB").save(tmp_in, format="PNG")

                sharp = max(0.0, min(1.0, float(sharpness)))
                if resize_x and resize_y:
                    scale_args = ["-Scale", str(int(resize_x)), str(int(resize_y))]
                else:
                    sc = float(scale or 2.0)
                    scale_args = ["-Scale", f"{sc:g}x", f"{sc:g}x"]

                cmd = [rt["exe_path"], *scale_args, "-Mode", "CAS", "-Sharpness", f"{sharp:.2f}", str(tmp_in), str(tmp_out)]
                env = os.environ.copy()
                if rt["wine_required"]:
                    cmd = [rt["wine_path"], *cmd]
                    if not env.get("WINEPREFIX"):
                        wprefix = self.ws.p("tools", "wineprefix")
                        wprefix.mkdir(parents=True, exist_ok=True)
                        env["WINEPREFIX"] = str(wprefix)
                    env.setdefault("WINEDEBUG", "-all")
                    lock_path = self.ws.p("state", "locks", "wineprefix.lock")
                    with InterprocessFileLock(lock_path, timeout=min(60.0, float(timeout))):
                        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
                else:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)

                if proc.returncode != 0 or not tmp_out.is_file():
                    err = (proc.stderr or proc.stdout or "FidelityFX_CLI failed").strip()[-400:]
                    raise RuntimeError(f"FSR execution failed (code={proc.returncode}): {err}")

                with Image.open(tmp_out) as up_im:
                    final_img = up_im.convert("RGB")
                    final_img.load()

                if color_boost:
                    final_img = ImageEnhance.Color(final_img).enhance(1.05)
                    final_img = ImageEnhance.Contrast(final_img).enhance(1.02)

                new_w, new_h = final_img.size
                final_img.save(out_file, format="PNG")
        except Exception as exc:
            if fallback_to_cpu:
                fb = self.upscale_image(
                    src,
                    engine="fsr-cas-cpu",
                    scale=scale,
                    resize_x=resize_x,
                    resize_y=resize_y,
                    sharpness=sharpness,
                    color_boost=color_boost,
                    output_dir=out_base,
                    timeout=timeout,
                    fallback_to_cpu=False,
                )
                fb["fallback_used"] = True
                fb["requested_engine"] = "fsr-1.0"
                fb["fallback_reason"] = str(exc)[:300]
                return fb
            raise

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "engine": "fsr-1.0",
            "input_path": str(src),
            "output_path": str(out_file),
            "orig_size": [orig_w, orig_h],
            "new_size": [new_w, new_h],
            "scale": scale if not (resize_x and resize_y) else None,
            "sharpness": sharp,
            "color_boost": bool(color_boost),
            "latency_ms": latency_ms,
        }
