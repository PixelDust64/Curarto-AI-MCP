"""Optional image optimizer, pure-pixel flattener ("pixel print"), metadata stripper,
conditional downscaler, and transparency-aware converter.

Key behaviors:
- 100% opt-in (both during Collect and on-demand inside Library).
- Leaves `.psd` project files completely untouched (never flattens `.psd`).
- "Pure Pixel Print" (`_bake_pure_pixels`): extracts ONLY the final visible rendered
  pixel buffer (`Image.frombytes`), discarding 100% of hidden container bloat — such as
  Photoshop/CSP exported XMP/8BIM layer histories inside PNGs, camera EXIF/MakerNotes/GPS,
  embedded preview thumbnails in JPEGs, and uncompressed chunks — after baking EXIF
  orientation and converting custom ICC color profiles to sRGB.
- Differentiates **real transparency** (`min(alpha) < 255`) from **fake/opaque alpha**
  (`RGBA` where every pixel has `alpha == 255`):
    * Fake/opaque alpha is automatically flattened to `RGB` (eliminating 32-bit bloat).
    * Real transparency is preserved (`RGBA`) when `alpha_mode == "preserve"` (default),
      or composited onto white/black only if `"flatten_white"` / `"flatten_black"` is chosen.
- Conditional triggers: can run only when resolution exceeds `only_above_px`
  AND/OR when file size exceeds `only_above_mb`.
- Never flattens animated GIF/WebP.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageCms, ImageOps

# Note: .psd is intentionally excluded so multi-layer project files stay untouched.
OPTIMIZABLE_EXTS = {
    ".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tiff", ".tif", ".avif",
}

BLOAT_INFO_KEYS = {
    "exif", "xmp", "xml:com.adobe.xmp", "photoshop", "icc_profile",
    "raw profile type exif", "raw profile type iptc", "raw profile type xmp",
    "comment", "software",
}


@dataclass
class OptimizeResult:
    changed: bool
    path: Path
    orig_bytes: int
    new_bytes: int
    orig_size: tuple[int, int] | None = None
    new_size: tuple[int, int] | None = None
    alpha_kind: str = "none"  # none | opaque_alpha | real_transparency | animated_skipped
    note: str = ""


def analyze_alpha(im: Image.Image) -> tuple[str, Image.Image]:
    """Inspect image transparency and return (alpha_kind, normalized_image).

    alpha_kind:
      - 'none': no alpha channel -> returned as RGB
      - 'opaque_alpha': had alpha channel/palette, but 100% of pixels are fully opaque -> returned as RGB
      - 'real_transparency': at least 1 pixel has alpha < 255 -> returned as RGBA
    """
    has_alpha = (
        im.mode in ("RGBA", "LA", "PA", "RGBa")
        or (im.mode == "P" and "transparency" in im.info)
        or ("transparency" in im.info)
    )
    if not has_alpha:
        return "none", (im if im.mode == "RGB" else im.convert("RGB"))

    rgba = im if im.mode == "RGBA" else im.convert("RGBA")
    a_min, _ = rgba.getchannel("A").getextrema()
    if a_min >= 255:
        return "opaque_alpha", rgba.convert("RGB")
    return "real_transparency", rgba


def _convert_icc_to_srgb(im: Image.Image) -> Image.Image:
    icc = im.info.get("icc_profile")
    if not icc:
        return im
    try:
        src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        dst_prof = ImageCms.createProfile("sRGB")
        target_mode = "RGBA" if im.mode == "RGBA" else "RGB"
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert(target_mode)
        converted = ImageCms.profileToProfile(im, src_prof, dst_prof, outputMode=im.mode)
        return converted if converted is not None else im
    except Exception:
        return im


def _has_embedded_bloat(info: dict[str, Any]) -> bool:
    for k, v in (info or {}).items():
        if not v:
            continue
        kl = str(k).lower()
        if kl in BLOAT_INFO_KEYS or "xmp" in kl or "exif" in kl or "photoshop" in kl or "iptc" in kl:
            return True
    return False


def _bake_pure_pixels(im: Image.Image) -> Image.Image:
    """Create a brand-new Image from raw visible pixel bytes ONLY (`info == {}`),
    guaranteeing zero residual chunks, layer XML, camera EXIF, or embedded thumbnails.
    """
    target_mode = "RGBA" if im.mode == "RGBA" else "RGB"
    if im.mode != target_mode:
        im = im.convert(target_mode)
    return Image.frombytes(target_mode, im.size, im.tobytes())


def _open_composite_image(path: Path) -> Image.Image | None:
    """Open standard images via Pillow, with pyvips fallback for complex TIFF composites."""
    ext = path.suffix.lower()
    try:
        im = Image.open(path)
        im.load()
        return im
    except Exception:
        if ext not in (".tiff", ".tif"):
            return None
        try:
            import pyvips  # type: ignore

            vim = pyvips.Image.new_from_file(str(path), access="sequential")
            if vim.bands == 1:
                vim = vim.colourspace("srgb")
            elif vim.bands > 4:
                vim = vim.extract_band(0, n=4)
            buf = vim.write_to_buffer(".png")
            im = Image.open(io.BytesIO(buf))
            im.load()
            return im
        except Exception:
            return None


def optimize_image_file(path: Path, cfg: dict[str, Any] | None) -> OptimizeResult:
    """Optionally bake pure visible pixels, strip embedded bloat, differentiate alpha,
    and/or downscale `path` (leaving `.psd` and animations untouched).
    """
    orig_bytes = path.stat().st_size if path.exists() else 0
    if not cfg or not cfg.get("enabled"):
        return OptimizeResult(False, path, orig_bytes, orig_bytes, note="disabled")

    ext = path.suffix.lower()
    if ext == ".psd":
        return OptimizeResult(False, path, orig_bytes, orig_bytes, note="psd_excluded")
    if ext not in OPTIMIZABLE_EXTS:
        return OptimizeResult(False, path, orig_bytes, orig_bytes, note="unsupported_ext")

    im = _open_composite_image(path)
    if im is None:
        return OptimizeResult(False, path, orig_bytes, orig_bytes, note="open_failed")

    # Never destroy multi-frame animations (animated GIF / animated WebP)
    is_anim = bool(getattr(im, "is_animated", False)) and int(getattr(im, "n_frames", 1)) > 1
    if is_anim and ext in (".gif", ".webp", ".avif"):
        w0, h0 = im.size
        im.close()
        return OptimizeResult(False, path, orig_bytes, orig_bytes, (w0, h0), (w0, h0), "animated_skipped", "animated")

    had_bloat = _has_embedded_bloat(im.info) or bool(im.getexif())

    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass

    w0, h0 = im.size
    long_side = max(w0, h0)

    only_above_px = int(cfg.get("only_above_px") or 0)
    only_above_mb = float(cfg.get("only_above_mb") or 0.0)
    only_above_bytes = int(only_above_mb * 1024 * 1024)

    # Evaluate conditional threshold triggers
    is_heavy_container = ext in (".tiff", ".tif", ".bmp") and bool(cfg.get("flatten_layers", True))
    if not is_heavy_container and (only_above_px > 0 or only_above_bytes > 0):
        px_triggered = only_above_px > 0 and long_side > only_above_px
        sz_triggered = only_above_bytes > 0 and orig_bytes > only_above_bytes
        if not (px_triggered or sz_triggered):
            im.close()
            return OptimizeResult(
                False, path, orig_bytes, orig_bytes, (w0, h0), (w0, h0),
                note="below_threshold",
            )

    # Convert custom ICC to sRGB before stripping metadata
    im = _convert_icc_to_srgb(im)

    # Differentiate real transparency vs fake opaque alpha
    alpha_kind, analyzed_im = analyze_alpha(im)
    if analyzed_im is not im:
        im.close()

    # Pure pixel print: strip 100% of embedded XMP/8BIM layer data, EXIF, thumbnails, and chunks
    clean_im = _bake_pure_pixels(analyzed_im)
    analyzed_im.close()

    alpha_mode = str(cfg.get("alpha_mode") or "preserve").lower()  # preserve | flatten_white | flatten_black
    if alpha_kind == "real_transparency" and alpha_mode in ("flatten_white", "flatten_black"):
        bg_color = (255, 255, 255, 255) if alpha_mode == "flatten_white" else (0, 0, 0, 255)
        bg = Image.new("RGBA", clean_im.size, bg_color)
        composited = Image.alpha_composite(bg, clean_im).convert("RGB")
        clean_im.close()
        bg.close()
        clean_im = _bake_pure_pixels(composited)
        composited.close()
        has_real_alpha = False
    else:
        has_real_alpha = (alpha_kind == "real_transparency")

    # Optional proportional downscaling
    max_px = int(cfg.get("max_dimension_px") or 0)
    resized = False
    if max_px > 0 and max(clean_im.size) > max_px:
        clean_im.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        resized = True

    w1, h1 = clean_im.size
    fmt_pref = str(cfg.get("format") or "keep").lower()  # keep | auto | webp | jpg | png
    quality = max(40, min(100, int(cfg.get("quality") or 88)))

    # Choose target format while protecting real transparency
    if fmt_pref == "keep":
        if has_real_alpha:
            if ext == ".webp":
                target_ext, pil_fmt = ".webp", "WEBP"
            else:
                target_ext, pil_fmt = ".png", "PNG"
        else:
            if ext in (".jpg", ".jpeg", ".jfif"):
                target_ext, pil_fmt = (".jpg" if ext == ".jfif" else ext), "JPEG"
            elif ext == ".png":
                target_ext, pil_fmt = ".png", "PNG"
            elif ext == ".webp":
                target_ext, pil_fmt = ".webp", "WEBP"
            else:
                target_ext, pil_fmt = ".webp", "WEBP"
    elif has_real_alpha:
        if fmt_pref == "png":
            target_ext, pil_fmt = ".png", "PNG"
        else:
            # 'auto', 'webp', or 'jpg' (cannot save RGBA as JPEG without losing alpha -> use WebP!)
            target_ext, pil_fmt = ".webp", "WEBP"
    else:
        if fmt_pref == "png":
            target_ext, pil_fmt = ".png", "PNG"
        elif fmt_pref == "jpg":
            target_ext, pil_fmt = ".jpg", "JPEG"
        elif fmt_pref == "webp":
            target_ext, pil_fmt = ".webp", "WEBP"
        else:
            # 'auto': keep .jpg if already JPEG, otherwise WebP gives best compression + clean strip
            target_ext, pil_fmt = (".jpg", "JPEG") if ext in (".jpg", ".jpeg") else (".webp", "WEBP")

    # Encode to memory buffer with zero metadata bloat (pure visible pixels)
    buf = io.BytesIO()
    if pil_fmt == "JPEG":
        clean_im.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
    elif pil_fmt == "WEBP":
        save_kw: dict[str, Any] = {"format": "WEBP", "quality": quality, "method": 4}
        if has_real_alpha:
            save_kw["alpha_quality"] = max(quality, 90)
        clean_im.save(buf, **save_kw)
    else:
        clean_im.save(buf, format="PNG", optimize=True, compress_level=9)

    encoded = buf.getvalue()
    new_bytes = len(encoded)
    clean_im.close()

    # Keep original if already clean & smaller, UNLESS we resized, stripped embedded metadata bloat,
    # dropped fake opaque alpha, flattened a heavy container (.tiff/.bmp), or explicitly changed format
    forced_transform = (
        resized
        or had_bloat
        or is_heavy_container
        or alpha_kind == "opaque_alpha"
        or (alpha_kind == "real_transparency" and alpha_mode in ("flatten_white", "flatten_black"))
        or (fmt_pref not in ("auto", "keep", "") and target_ext != ext)
    )
    if not forced_transform and new_bytes >= orig_bytes:
        return OptimizeResult(
            False, path, orig_bytes, orig_bytes, (w0, h0), (w0, h0), alpha_kind,
            note="kept_original_smaller",
        )

    out_path = path.with_suffix(target_ext)
    out_path.write_bytes(encoded)
    if out_path != path and path.exists():
        path.unlink(missing_ok=True)

    return OptimizeResult(
        True, out_path, orig_bytes, new_bytes, (w0, h0), (w1, h1), alpha_kind,
        note=f"{pil_fmt.lower()}_q{quality}",
    )
