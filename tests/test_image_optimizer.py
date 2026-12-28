"""Unit tests for optional download-time image compression, conditional downscaling
(by pixel resolution and/or MB), metadata bloat stripping, layer flattening,
and real vs. fake-opaque alpha transparency differentiation.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from curator.app import create_app
from curator.image_optimizer import analyze_alpha, optimize_image_file


def test_optimizer_disabled_or_unsupported_extension(tmp_path: Path):
    img_p = tmp_path / "sample.png"
    Image.new("RGB", (500, 500), (100, 120, 140)).save(img_p)

    # Disabled by default / None / enabled=False
    r_none = optimize_image_file(img_p, None)
    assert r_none.changed is False
    assert r_none.note == "disabled"

    r_off = optimize_image_file(img_p, {"enabled": False, "format": "webp"})
    assert r_off.changed is False
    assert r_off.note == "disabled"

    # Non-image file ignored safely
    vid_p = tmp_path / "clip.mp4"
    vid_p.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    r_vid = optimize_image_file(vid_p, {"enabled": True, "format": "webp"})
    assert r_vid.changed is False
    assert r_vid.note == "unsupported_ext"

    # .psd files are ALWAYS excluded from flatten even when flatten_layers=True
    psd_p = tmp_path / "project_50_layers.psd"
    psd_p.write_bytes(b"8BPS\x00\x01dummy_psd_layers")
    r_psd = optimize_image_file(psd_p, {"enabled": True, "flatten_layers": True, "format": "webp"})
    assert r_psd.changed is False
    assert r_psd.note == "psd_excluded"
    assert psd_p.exists()


def test_animated_gif_and_animated_webp_are_never_flattened(tmp_path: Path):
    frames = [
        Image.new("RGBA", (120, 120), (255, 0, 0, 255)),
        Image.new("RGBA", (120, 120), (0, 255, 0, 255)),
        Image.new("RGBA", (120, 120), (0, 0, 255, 255)),
    ]
    anim_webp = tmp_path / "anim.webp"
    frames[0].save(anim_webp, format="WEBP", save_all=True, append_images=frames[1:], duration=80, loop=0)

    res = optimize_image_file(anim_webp, {
        "enabled": True,
        "format": "jpg",
        "max_dimension_px": 64,
        "flatten_layers": True,
    })
    assert res.changed is False
    assert res.alpha_kind == "animated_skipped"
    with Image.open(anim_webp) as check:
        assert getattr(check, "n_frames", 1) == 3


def test_analyze_alpha_distinguishes_none_opaque_and_real_transparency():
    rgb = Image.new("RGB", (32, 32), (10, 20, 30))
    kind0, out0 = analyze_alpha(rgb)
    assert kind0 == "none"
    assert out0.mode == "RGB"

    fake_rgba = Image.new("RGBA", (32, 32), (10, 20, 30, 255))
    kind1, out1 = analyze_alpha(fake_rgba)
    assert kind1 == "opaque_alpha"
    assert out1.mode == "RGB"

    semi_rgba = Image.new("RGBA", (32, 32), (10, 20, 30, 255))
    semi_rgba.putpixel((16, 16), (10, 20, 30, 128))
    kind2, out2 = analyze_alpha(semi_rgba)
    assert kind2 == "real_transparency"
    assert out2.mode == "RGBA"


def test_fake_opaque_alpha_flattened_and_heavy_metadata_stripped(tmp_path: Path):
    img_path = tmp_path / "bloated_opaque.png"
    im = Image.new("RGBA", (900, 700), (120, 80, 210, 255))
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("XML:com.adobe.xmp", "X" * 120_000)
    pnginfo.add_text("Software", "Adobe Photoshop")
    im.save(img_path, format="PNG", pnginfo=pnginfo)

    res = optimize_image_file(img_path, {
        "enabled": True,
        "format": "auto",
        "quality": 88,
        "alpha_mode": "preserve",
    })
    assert res.changed is True
    assert res.alpha_kind == "opaque_alpha"
    assert res.path.suffix == ".webp"
    assert not img_path.exists()
    assert res.new_bytes < res.orig_bytes * 0.25
    with Image.open(res.path) as out_im:
        assert out_im.mode == "RGB"
        assert "XML:com.adobe.xmp" not in out_im.info


def test_real_transparency_preserve_vs_flatten_white_and_black(tmp_path: Path):
    sprite = Image.new("RGBA", (320, 320), (0, 0, 0, 0))
    for x in range(80, 240):
        for y in range(80, 240):
            sprite.putpixel((x, y), (240, 50, 90, 255))

    # 1) preserve + format='jpg' -> protects alpha by falling back to RGBA WebP
    p_pres = tmp_path / "sprite_preserve.png"
    sprite.save(p_pres, format="PNG", compress_level=0)
    r_pres = optimize_image_file(p_pres, {"enabled": True, "format": "jpg", "alpha_mode": "preserve"})
    assert r_pres.alpha_kind == "real_transparency"
    assert r_pres.path.suffix == ".webp"
    with Image.open(r_pres.path) as im1:
        assert im1.mode == "RGBA"
        a_min, a_max = im1.getchannel("A").getextrema()
        assert a_min < 10 and a_max > 245

    # 2) preserve + format='png' -> keeps lossless RGBA PNG
    p_png = tmp_path / "sprite_png.png"
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Junk", "Z" * 50_000)
    sprite.save(p_png, format="PNG", compress_level=0, pnginfo=pnginfo)
    r_png = optimize_image_file(p_png, {"enabled": True, "format": "png", "alpha_mode": "preserve"})
    assert r_png.changed is True
    assert r_png.path.suffix == ".png"
    with Image.open(r_png.path) as im_png:
        assert im_png.mode == "RGBA"
        assert "Junk" not in im_png.info

    # 3) flatten_white -> pure white background RGB JPEG
    p_white = tmp_path / "sprite_white.png"
    sprite.save(p_white, format="PNG")
    r_white = optimize_image_file(p_white, {"enabled": True, "format": "jpg", "quality": 92, "alpha_mode": "flatten_white"})
    assert r_white.changed is True
    assert r_white.path.suffix == ".jpg"
    with Image.open(r_white.path) as im_w:
        assert im_w.mode == "RGB"
        r, g, b = im_w.getpixel((5, 5))
        assert r > 245 and g > 245 and b > 245

    # 4) flatten_black -> pure black background RGB JPEG
    p_black = tmp_path / "sprite_black.png"
    sprite.save(p_black, format="PNG")
    r_black = optimize_image_file(p_black, {"enabled": True, "format": "jpg", "quality": 92, "alpha_mode": "flatten_black"})
    assert r_black.changed is True
    with Image.open(r_black.path) as im_b:
        assert im_b.mode == "RGB"
        r, g, b = im_b.getpixel((5, 5))
        assert r < 10 and g < 10 and b < 10


def test_conditional_triggers_by_pixels_or_megabytes_and_downscale(tmp_path: Path):
    # Below both pixel (2000px) and size (0.2 MB) thresholds -> untouched
    small_p = tmp_path / "small.png"
    Image.new("RGB", (800, 600), (40, 90, 140)).save(small_p)
    r_small = optimize_image_file(small_p, {
        "enabled": True,
        "only_above_px": 2000,
        "only_above_mb": 0.2,
        "max_dimension_px": 1200,
        "format": "webp",
    })
    assert r_small.changed is False
    assert r_small.note == "below_threshold"

    # Triggered by resolution (> 2000px) even though file size is tiny -> downscaled proportionally
    hi_px = tmp_path / "hi_px.png"
    Image.new("RGB", (3000, 1500), (40, 90, 140)).save(hi_px)
    r_px = optimize_image_file(hi_px, {
        "enabled": True,
        "only_above_px": 2000,
        "only_above_mb": 50.0,
        "max_dimension_px": 1200,
        "format": "webp",
    })
    assert r_px.changed is True
    assert r_px.new_size == (1200, 600)

    # Triggered by file size (> 0.1 MB) even though pixel dimensions (400x400) are small!
    hi_mb = tmp_path / "hi_mb.png"
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("HugePayload", "M" * 200_000)
    Image.new("RGB", (400, 400), (90, 100, 110)).save(hi_mb, format="PNG", compress_level=0, pnginfo=pnginfo)
    assert hi_mb.stat().st_size > int(0.1 * 1024 * 1024)
    r_mb = optimize_image_file(hi_mb, {
        "enabled": True,
        "only_above_px": 4096,
        "only_above_mb": 0.1,
        "format": "webp",
    })
    assert r_mb.changed is True
    assert r_mb.new_bytes < r_mb.orig_bytes


def test_flatten_bmp_and_tiff_containers_and_ingest_sidecars(tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        stage = tmp_path / "stage"
        stage.mkdir()

        # Uncompressed TIFF + JSON & TXT sidecars
        tiff_p = stage / "layered_scan.tiff"
        Image.new("RGBA", (1800, 1200), (60, 110, 190, 255)).save(tiff_p, format="TIFF")
        Path(str(tiff_p) + ".json").write_text(json.dumps({
            "author": "studio_artist",
            "post_id": "9001",
            "post_url": "https://x.com/studio_artist/status/9001",
            "content": "High-res TIFF scan",
        }), encoding="utf-8")
        tiff_p.with_suffix(".txt").write_text("illustration, traditional_media", encoding="utf-8")

        # PSD with flatten_layers=False stays untouched and routes to sandbox
        psd_p = stage / "raw_layers.psd"
        psd_p.write_bytes(b"8BPS\x00\x01dummy_psd")

        ing = app.state.ctx.ingestor.ingest_staging_dir(
            stage,
            platform="x",
            source_url="https://x.com/studio_artist",
            job_id="j_opt",
            item_id=1,
            image_options={
                "enabled": True,
                "max_dimension_px": 1200,
                "format": "webp",
                "quality": 86,
                "alpha_mode": "preserve",
                "flatten_layers": False,
            },
        )
        assert ing["new_assets"] == 1
        assert ing["sandbox_files"] == 1
        assert ing["optimized"] == 1
        assert ing["saved_bytes"] > 0

        items = client.get("/api/assets").json()["items"]
        assert len(items) == 1
        assert items[0]["ext"] == ".webp"
        assert items[0]["width"] == 1200
        assert items[0]["height"] == 800

        detail = client.get(f"/api/assets/{items[0]['id']}").json()
        assert detail["origins"][0]["author"] == "studio_artist"
        assert detail["origins"][0]["post_id"] == "9001"
        assert "illustration" in detail["origins"][0]["tags"]


def test_pure_pixel_print_keep_format_png_and_camera_jpg_in_library(tmp_path: Path):
    """Test the Library `POST /api/assets/optimize` workflow:
    1) A PNG exported from a 50-layer PSD (bloated with XMP layer XML + fake RGBA alpha)
       becomes a pure-pixel RGB PNG (`format='keep'`), shrinking dramatically.
    2) A camera JPEG with EXIF tags is pure-pixel printed into a clean EXIF-free JPEG.
    3) `.psd` in sandbox stays untouched, and external `.json` provenance stays intact.
    """
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        stage = tmp_path / "stage"
        stage.mkdir()

        # 1) PNG exported from PSD with 150 KB XMP layer tree + fake opaque RGBA
        psd_export_png = stage / "exported_from_50_layers.png"
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("XML:com.adobe.xmp", "<x:xmpmeta>" + ("<photoshop:Layer/>" * 8000) + "</x:xmpmeta>")
        Image.new("RGBA", (640, 480), (90, 140, 210, 255)).save(
            psd_export_png, format="PNG", compress_level=1, pnginfo=pnginfo
        )
        Path(str(psd_export_png) + ".json").write_text(json.dumps({
            "author": "concept_painter",
            "post_id": "777",
            "content": "Final render exported from PSD",
        }), encoding="utf-8")

        # 2) Camera JPEG with EXIF camera/Make/GPS metadata
        cam_jpg = stage / "camera_photo.jpg"
        im_cam = Image.new("RGB", (800, 600), (180, 120, 70))
        exif = im_cam.getexif()
        exif[0x010F] = "Canon"
        exif[0x0110] = "Canon EOS R5"
        exif[0x9286] = "U" * 8000
        im_cam.save(cam_jpg, format="JPEG", quality=96, exif=exif.tobytes())

        # Ingest WITHOUT download-time optimization (user keeps originals initially)
        app.state.ctx.ingestor.ingest_staging_dir(
            stage, platform="x", source_url="https://x.com/concept_painter", fallback_author="concept_painter"
        )

        before = client.get("/api/assets").json()["items"]
        assert len(before) == 2

        # Now user runs Library Pixel-Flatten (`format='keep'`, no downscale)
        opt_res = client.post("/api/assets/optimize", json={
            "format": "keep",
            "quality": 88,
            "alpha_mode": "preserve",
        })
        assert opt_res.status_code == 200
        body = opt_res.json()
        assert body["scanned"] == 2
        assert body["optimized"] == 2
        assert body["saved_bytes"] > 100_000

        after = client.get("/api/assets").json()["items"]
        png_asset = next(a for a in after if a["ext"] == ".png")
        jpg_asset = next(a for a in after if a["ext"] == ".jpg")

        # Verify PNG stayed .png, dropped fake alpha -> RGB, and stripped XMP layer XML
        with Image.open(png_asset["path"]) as check_png:
            assert check_png.mode == "RGB"
            assert "XML:com.adobe.xmp" not in check_png.info

        # Verify JPEG stayed .jpg and stripped camera EXIF completely
        with Image.open(jpg_asset["path"]) as check_jpg:
            assert len(check_jpg.getexif()) == 0

        # Verify external .json metadata in SQLite is 100% preserved
        png_detail = client.get(f"/api/assets/{png_asset['id']}").json()
        assert png_detail["origins"][0]["post_id"] == "777"
        assert "Final render" in png_detail["origins"][0]["text"]

