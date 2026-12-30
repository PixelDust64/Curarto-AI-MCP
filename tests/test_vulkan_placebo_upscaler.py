"""Unit tests for the cross-vendor Vulkan + libplacebo upscaler backend and fallbacks."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from curator.app import create_app
from curator.config import Settings
from curator.vision import upscaler as up_mod
from curator.vision.upscaler import (
    FSR_SHADER_REL,
    UpscalerService,
    detect_vulkan_placebo_runtime,
    enumerate_vulkan_devices,
    probe_fsr_wine_runtime,
    select_best_vulkan_device,
)
from curator.workspace import Workspace


def _make_sample(path: Path, size: tuple[int, int] = (128, 96)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (80, 135, 210)).save(path, format="PNG")
    return path


def test_select_best_vulkan_device_prefers_discrete_and_skips_cpu():
    devices = [
        {"index": 0, "name": "Intel(R) UHD Graphics", "type": "INTEGRATED_GPU"},
        {"index": 1, "name": "NVIDIA CMP 170HX", "type": "DISCRETE_GPU"},
        {"index": 2, "name": "llvmpipe", "type": "CPU"},
    ]
    best = select_best_vulkan_device(devices)
    assert best is not None
    assert best["index"] == 1
    assert best["type"] == "DISCRETE_GPU"

    # Integrated GPU is chosen when no discrete GPU exists
    best_igpu = select_best_vulkan_device([devices[0], devices[2]])
    assert best_igpu is not None
    assert best_igpu["index"] == 0

    # Pure software llvmpipe is NOT selected as a hardware GPU
    assert select_best_vulkan_device([devices[2]]) is None
    assert select_best_vulkan_device([]) is None


def test_enumerate_vulkan_devices_is_safe():
    # Should never crash regardless of whether libvulkan is installed or sandboxed
    devs = enumerate_vulkan_devices()
    assert isinstance(devs, list)
    for d in devs:
        assert {"index", "name", "type", "vendor_id", "api_version"}.issubset(d.keys())


def test_detect_vulkan_placebo_runtime_ready_and_missing(tmp_path: Path):
    ws = Workspace(Settings(workspace=tmp_path / "ws"))
    ws.ensure()
    up_mod._VULKAN_PLACEBO_CACHE.clear()

    fake_devs = [
        {"index": 0, "name": "Intel UHD", "type": "INTEGRATED_GPU"},
        {"index": 1, "name": "NVIDIA CMP 170HX", "type": "DISCRETE_GPU"},
    ]

    # Case 1: ffmpeg missing -> ready=False with clear diagnostic
    with patch("curator.vision.upscaler.shutil.which", return_value=None), \
         patch("curator.vision.upscaler.enumerate_vulkan_devices", return_value=fake_devs):
        rt = detect_vulkan_placebo_runtime(ws, force_refresh=True)
        assert rt["ready"] is False
        assert rt["fallback_recommended"] is True
        assert "ffmpeg not found" in rt["diagnostic"]

    # Case 2: ffmpeg present + libplacebo filter + discrete GPU -> ready=True, picks index 1
    fake_filters_ok = type("Proc", (), {"returncode": 0, "stdout": " ... libplacebo V->V Apply libplacebo\n", "stderr": ""})()
    with patch("curator.vision.upscaler.shutil.which", return_value="/usr/bin/ffmpeg"), \
         patch("curator.vision.upscaler.enumerate_vulkan_devices", return_value=fake_devs), \
         patch("curator.vision.upscaler.subprocess.run", return_value=fake_filters_ok):
        rt = detect_vulkan_placebo_runtime(ws, force_refresh=True)
        assert rt["ready"] is True
        assert rt["libplacebo_filter"] is True
        assert rt["selected_device"]["index"] == 1
        assert rt["selected_device"]["name"] == "NVIDIA CMP 170HX"

    # Case 3: ffmpeg present but built without libplacebo -> ready=False
    fake_filters_no = type("Proc", (), {"returncode": 0, "stdout": " ... scale V->V\n", "stderr": ""})()
    with patch("curator.vision.upscaler.shutil.which", return_value="/usr/bin/ffmpeg"), \
         patch("curator.vision.upscaler.enumerate_vulkan_devices", return_value=fake_devs), \
         patch("curator.vision.upscaler.subprocess.run", return_value=fake_filters_no):
        rt = detect_vulkan_placebo_runtime(ws, force_refresh=True)
        assert rt["ready"] is False
        assert "without --enable-libplacebo" in rt["diagnostic"]


def test_upscale_vulkan_placebo_command_shader_and_cache(tmp_path: Path):
    ws = Workspace(Settings(workspace=tmp_path / "ws"))
    ws.ensure()
    up_mod._VULKAN_PLACEBO_CACHE.clear()
    sample = _make_sample(tmp_path / "in.png", (128, 96))

    # Seed optional custom FSR.glsl shader
    shader = ws.p(*FSR_SHADER_REL.parts)
    shader.parent.mkdir(parents=True, exist_ok=True)
    shader.write_text("// FSR shader placeholder\n", encoding="utf-8")

    captured: dict = {}

    def _fake_run(cmd, *a, **kw):
        if "-filters" in cmd:
            return type("Proc", (), {"returncode": 0, "stdout": "libplacebo\n", "stderr": ""})()
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kw.get("env") or {})
        out_p = Path(cmd[-1])
        Image.new("RGB", (256, 192), (90, 145, 220)).save(out_p, format="PNG")
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    fake_devs = [
        {"index": 0, "name": "Intel UHD", "type": "INTEGRATED_GPU"},
        {"index": 1, "name": "NVIDIA CMP 170HX", "type": "DISCRETE_GPU"},
    ]

    with patch("curator.vision.upscaler.shutil.which", return_value="/usr/bin/ffmpeg"), \
         patch("curator.vision.upscaler.enumerate_vulkan_devices", return_value=fake_devs), \
         patch("curator.vision.upscaler.subprocess.run", side_effect=_fake_run):
        svc = UpscalerService(ws)
        res = svc.upscale_image(sample, engine="fsr-vulkan-placebo", scale=2.0, sharpness=0.8, color_boost=True)

    assert res["ok"] is True
    assert res["engine"] == "fsr-vulkan-placebo"
    assert res["orig_size"] == [128, 96]
    assert res["new_size"] == [256, 192]
    assert res["shader_used"] is True
    assert res["vulkan_device"]["index"] == 1
    assert Path(res["output_path"]).is_file()

    # Verify exact Vulkan discrete device selection + libplacebo filter + shader cache
    cmd_str = " ".join(captured["cmd"])
    assert "-init_hw_device vulkan=vk:1" in cmd_str
    assert "libplacebo=w=256:h=192" in cmd_str
    assert "custom_shader_path=" in cmd_str
    assert "PL_SHADER_CACHE_DIR" in captured["env"]


def test_upscale_vulkan_placebo_fallback_and_auto_routing(tmp_path: Path):
    ws = Workspace(Settings(workspace=tmp_path / "ws"))
    ws.ensure()
    up_mod._VULKAN_PLACEBO_CACHE.clear()
    sample = _make_sample(tmp_path / "lowres.png", (100, 80))
    svc = UpscalerService(ws)

    # 1. Unavailable runtime -> explicit fsr-vulkan-placebo falls back to fsr-cas-cpu
    with patch("curator.vision.upscaler.shutil.which", return_value=None), \
         patch("curator.vision.upscaler.enumerate_vulkan_devices", return_value=[]):
        res = svc.upscale_image(sample, engine="fsr-vulkan-placebo", scale=2.0, fallback_to_cpu=True)
        assert res["ok"] is True
        assert res["engine"] == "fsr-cas-cpu"
        assert res["fallback_used"] is True
        assert res["requested_engine"] == "fsr-vulkan-placebo"
        assert res["new_size"] == [200, 160]

        # engine="auto" routes straight to fsr-cas-cpu when Vulkan+libplacebo is absent
        res_auto = svc.upscale_image(sample, engine="auto", scale=2.0)
        assert res_auto["ok"] is True
        assert res_auto["engine"] == "fsr-cas-cpu"
        assert res_auto["new_size"] == [200, 160]

    # 2. Runtime ready, but ffmpeg execution fails -> automatic fallback to fsr-cas-cpu
    up_mod._VULKAN_PLACEBO_CACHE.clear()
    fake_devs = [{"index": 0, "name": "AMD RX 7900", "type": "DISCRETE_GPU"}]

    def _fail_exec(cmd, *a, **kw):
        if "-filters" in cmd:
            return type("Proc", (), {"returncode": 0, "stdout": "libplacebo\n", "stderr": ""})()
        return type("Proc", (), {"returncode": 1, "stdout": "", "stderr": "vkCreateDevice failed"})()

    with patch("curator.vision.upscaler.shutil.which", return_value="/usr/bin/ffmpeg"), \
         patch("curator.vision.upscaler.enumerate_vulkan_devices", return_value=fake_devs), \
         patch("curator.vision.upscaler.subprocess.run", side_effect=_fail_exec):
        res_fb = svc.upscale_image(sample, engine="fsr-vulkan-placebo", scale=2.0, fallback_to_cpu=True)
        assert res_fb["ok"] is True
        assert res_fb["engine"] == "fsr-cas-cpu"
        assert res_fb["fallback_used"] is True
        assert "vkCreateDevice failed" in res_fb["fallback_reason"]


def test_probe_fsr_wine_runtime_uses_no_args_and_detects_headless_nodrv(tmp_path: Path):
    ws = Workspace(Settings(workspace=tmp_path / "ws"))
    ws.ensure()
    up_mod._FSR_PROBE_CACHE.clear()
    exe = ws.p("tools", "FidelityFX_CLI.exe")
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ" + b"\x00" * 64)

    seen_cmd: list[str] = []

    def _fake_wine(cmd, *a, **kw):
        seen_cmd[:] = list(cmd)
        return type(
            "Proc",
            (),
            {
                "returncode": 1,
                "stdout": "FidelityFX-CLI 1.0.3",
                "stderr": "0044:err:winediag:nodrv_CreateWindow Application tried to create a window",
            },
        )()

    with patch("curator.vision.upscaler.subprocess.run", side_effect=_fake_wine):
        rt = probe_fsr_wine_runtime(ws, exe, "/usr/local/bin/wine64")

    # Must invoke FidelityFX_CLI.exe WITHOUT '-help'
    assert seen_cmd == ["/usr/local/bin/wine64", str(exe)]
    assert rt["runtime_verified"] is False
    assert rt["fallback_recommended"] is True
    assert "nodrv_CreateWindow" in rt["diagnostic"]


def test_rest_api_exposes_vulkan_placebo_engine(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    up_mod._VULKAN_PLACEBO_CACHE.clear()
    ws = tmp_path / "ws"
    sample = _make_sample(tmp_path / "api_in.png", (64, 64))
    app = create_app(ws)

    with TestClient(app) as client:
        eng = client.get("/api/upscale/engines").json()
        ids = [e["id"] for e in eng["engines"]]
        assert "fsr-vulkan-placebo" in ids
        assert ids[0] == "fsr-vulkan-placebo"

        # Calling POST /api/upscale with fsr-vulkan-placebo gracefully falls back when ffmpeg is absent
        with patch("curator.vision.upscaler.shutil.which", return_value=None):
            up_mod._VULKAN_PLACEBO_CACHE.clear()
            r = client.post("/api/upscale", json={"path": str(sample), "engine": "fsr-vulkan-placebo", "scale": 2})
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert body["engine"] == "fsr-cas-cpu"
            assert body["fallback_used"] is True
            assert body["new_size"] == [128, 128]
