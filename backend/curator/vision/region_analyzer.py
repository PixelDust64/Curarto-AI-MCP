"""Phase 2: Spatial Region Analyzer (Axis C) & Non-Destructive Smart Crop Proposer.

Extracts continuous spatial signals:
  - UI chrome / letterbox bars (`ui_chrome_ratio`, `inner_frame_xyxy`, `is_mobile_aspect`)
  - Text layout density (`text_area_ratio`, `peripheral_text_ratio`, `interior_text_ratio`) via RapidOCR
  - Watermark & IRL object area ratios (`yolo11x-watermark`, `yolo-v11-bbox`, `yolo-character-face`)
  - Closed-loop Smart Crop proposals with optional SAM-HQ mask refinement and 5 safety guardrails.

Never modifies original files in `library/raw/`; QA previews are written exclusively to
`workspace/sandbox/smart_crop_qa/`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..model_runner import VisionModelRunner
from ..workspace import Workspace

IRL_UI_COCO_CLASSES = {"cell phone", "laptop", "tv", "book", "keyboard", "mouse", "remote", "Monitor"}


def detect_ui_chrome_and_inner_frame(img_bgr: np.ndarray) -> dict[str, Any]:
    """Detect uniform/low-entropy top/bottom/left/right UI chrome or letterbox bars in < 5 ms."""
    h, w = img_bgr.shape[:2]
    if h < 64 or w < 64:
        return {
            "ui_chrome_ratio": 0.0,
            "is_mobile_aspect": False,
            "inner_frame_xyxy": [0, 0, w, h],
            "has_ui_bars": False,
        }

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Row and column standard deviations + Sobel horizontal/vertical edge strength
    row_std = gray.std(axis=1)
    col_std = gray.std(axis=0)

    def _scan_band(stds: np.ndarray, max_frac: float = 0.28, thr: float = 16.0) -> tuple[int, int]:
        length = len(stds)
        limit = int(length * max_frac)
        start = 0
        while start < limit and float(stds[start]) < thr:
            start += 1
        end = length
        while (length - end) < limit and end > start + 32 and float(stds[end - 1]) < thr:
            end -= 1
        return start, end

    y1, y2 = _scan_band(row_std, max_frac=0.30, thr=18.0)
    x1, x2 = _scan_band(col_std, max_frac=0.22, thr=18.0)

    # Secondary check: abrupt horizontal divider lines (e.g. X/Twitter header & footer bars with icons)
    if (y1 == 0 and y2 == h) and h >= 200:
        sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
        top_lim = int(h * 0.24)
        bot_lim = int(h * 0.76)
        top_peak = int(np.argmax(sobel_y[12:top_lim]) + 12) if top_lim > 16 else 0
        bot_peak = int(np.argmax(sobel_y[bot_lim : h - 12]) + bot_lim) if (h - 12) > bot_lim else h
        if top_peak > 20 and float(sobel_y[top_peak]) > float(sobel_y.mean() * 3.2) and float(row_std[:top_peak].mean()) < 34.0:
            y1 = top_peak + 2
        if bot_peak < h - 20 and float(sobel_y[bot_peak]) > float(sobel_y.mean() * 3.2) and float(row_std[bot_peak:].mean()) < 34.0:
            y2 = bot_peak - 2

    inner_area = max(0, x2 - x1) * max(0, y2 - y1)
    total_area = float(max(1, w * h))
    chrome_ratio = round(max(0.0, 1.0 - (inner_area / total_area)), 4)
    aspect = max(h / float(w), w / float(h))
    is_mobile = aspect >= 1.85

    return {
        "ui_chrome_ratio": chrome_ratio,
        "is_mobile_aspect": is_mobile,
        "inner_frame_xyxy": [int(x1), int(y1), int(x2), int(y2)],
        "has_ui_bars": chrome_ratio >= 0.07,
    }


def _poly_to_xyxy(poly: list[list[float]], w: int, h: int) -> list[int]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [
        max(0, min(w, int(round(min(xs))))),
        max(0, min(h, int(round(min(ys))))),
        max(0, min(w, int(round(max(xs))))),
        max(0, min(h, int(round(max(ys))))),
    ]


def _boxes_intersect(a: list[int], b: list[int], margin: int = 0) -> bool:
    ax1, ay1, ax2, ay2 = a[0] - margin, a[1] - margin, a[2] + margin, a[3] + margin
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def _box_cuts_subject(crop: list[int], subj: list[int], safety_px: int = 12) -> bool:
    """Return True if `crop` boundary slices through `subj` rather than containing or excluding it."""
    cx1, cy1, cx2, cy2 = crop
    sx1, sy1, sx2, sy2 = subj
    if not _boxes_intersect(crop, subj):
        return False
    inside = (
        sx1 >= (cx1 - safety_px)
        and sy1 >= (cy1 - safety_px)
        and sx2 <= (cx2 + safety_px)
        and sy2 <= (cy2 + safety_px)
    )
    return not inside


class RegionAnalyzer:
    def __init__(self, ws: Workspace, runner: VisionModelRunner):
        self.ws = ws
        self.runner = runner
        self.qa_dir = ws.p("sandbox", "smart_crop_qa")

    def analyze_regions(
        self,
        image_path: Path,
        *,
        run_ocr: bool = True,
        run_yolo: bool = False,
        run_watermark: bool = False,
        device: str = "auto",
    ) -> dict[str, Any]:
        """Extract Axis C spatial properties and localized bounding boxes."""
        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Cannot decode image: {image_path}")
        h, w = img_bgr.shape[:2]
        total_area = float(max(1, w * h))

        ui_info = detect_ui_chrome_and_inner_frame(img_bgr)
        ix1, iy1, ix2, iy2 = ui_info["inner_frame_xyxy"]

        ocr_boxes: list[dict[str, Any]] = []
        text_mask = np.zeros((h, w), dtype=np.uint8)
        if run_ocr:
            res = self.runner.invoke("rapidocr", path=str(image_path), device=device)
            if res.get("ok") and isinstance(res.get("results"), list) and res["results"]:
                for line in res["results"][0].get("lines") or []:
                    box = line.get("box")
                    if not box:
                        continue
                    xyxy = _poly_to_xyxy(box, w, h)
                    ocr_boxes.append({
                        "text": str(line.get("text") or ""),
                        "conf": float(line.get("conf") or 0.0),
                        "xyxy": xyxy,
                    })
                    text_mask[xyxy[1] : xyxy[3], xyxy[0] : xyxy[2]] = 1

                # Tighten top/bottom inner frame by subtracting peripheral UI text headers/footers
                for ob in ocr_boxes:
                    ox1, oy1, ox2, oy2 = ob["xyxy"]
                    if oy2 <= int(h * 0.25) and oy2 > iy1:
                        iy1 = min(int(h * 0.35), oy2 + 6)
                    elif oy1 >= int(h * 0.78) and oy1 < iy2:
                        iy2 = max(int(h * 0.65), oy1 - 6)

        text_area_ratio = round(float(text_mask.sum()) / total_area, 4)
        inner_h = max(1, iy2 - iy1)
        inner_w = max(1, ix2 - ix1)
        interior_text_ratio = round(
            float(text_mask[iy1:iy2, ix1:ix2].sum()) / float(inner_h * inner_w),
            4,
        )

        yolo_boxes: list[dict[str, Any]] = []
        subject_boxes: list[list[int]] = []
        irl_mask = np.zeros((h, w), dtype=np.uint8)
        if run_yolo:
            yres = self.runner.invoke("yolo-v11-bbox", path=str(image_path), device=device)
            if yres.get("ok") and isinstance(yres.get("results"), list) and yres["results"]:
                for det in yres["results"][0].get("detections") or []:
                    lbl = str(det.get("label") or "")
                    xyxy = [int(round(v)) for v in (det.get("xyxy") or [0, 0, 0, 0])]
                    yolo_boxes.append({"label": lbl, "conf": float(det.get("conf") or 0.0), "xyxy": xyxy})
                    if lbl in IRL_UI_COCO_CLASSES:
                        irl_mask[max(0, xyxy[1]) : min(h, xyxy[3]), max(0, xyxy[0]) : min(w, xyxy[2])] = 1
                    if lbl == "person":
                        subject_boxes.append(xyxy)

            fres = self.runner.invoke("yolo-character-face", path=str(image_path), device=device)
            if fres.get("ok") and isinstance(fres.get("results"), list) and fres["results"]:
                for fdet in fres["results"][0].get("faces") or fres["results"][0].get("detections") or []:
                    xyxy = [int(round(v)) for v in (fdet.get("xyxy") or [0, 0, 0, 0])]
                    if xyxy[2] > xyxy[0]:
                        subject_boxes.append(xyxy)

        wm_boxes: list[dict[str, Any]] = []
        wm_mask = np.zeros((h, w), dtype=np.uint8)
        if run_watermark:
            wres = self.runner.invoke("yolo11x-watermark", path=str(image_path), device=device)
            if wres.get("ok") and isinstance(wres.get("results"), list) and wres["results"]:
                for wm in wres["results"][0].get("watermarks") or []:
                    xyxy = [int(round(v)) for v in (wm.get("xyxy") or [0, 0, 0, 0])]
                    wm_boxes.append({"conf": float(wm.get("conf") or 0.0), "xyxy": xyxy})
                    wm_mask[max(0, xyxy[1]) : min(h, xyxy[3]), max(0, xyxy[0]) : min(w, xyxy[2])] = 1

        irl_area_ratio = round(float(irl_mask.sum()) / total_area, 4)
        wm_area_ratio = round(float(wm_mask.sum()) / total_area, 4)
        refined_inner = [int(ix1), int(iy1), int(ix2), int(iy2)]
        refined_chrome = round(max(0.0, 1.0 - ((max(0, ix2 - ix1) * max(0, iy2 - iy1)) / total_area)), 4)

        return {
            "width": w,
            "height": h,
            "text_area_ratio": text_area_ratio,
            "interior_text_ratio": interior_text_ratio,
            "text_box_count": len(ocr_boxes),
            "ui_chrome_ratio": refined_chrome,
            "is_mobile_aspect": ui_info["is_mobile_aspect"],
            "watermark_area_ratio": wm_area_ratio,
            "irl_object_area_ratio": irl_area_ratio,
            "has_text_overlay": len(ocr_boxes) > 0,
            "has_watermark": len(wm_boxes) > 0,
            "has_ui_frame": refined_chrome >= 0.08 or ui_info["is_mobile_aspect"],
            "has_irl_object": irl_area_ratio > 0.02,
            "candidate_crop_xyxy": refined_inner,
            "ocr_boxes": ocr_boxes,
            "yolo_boxes": yolo_boxes,
            "watermark_boxes": wm_boxes,
            "subject_boxes": subject_boxes,
        }

    def propose_smart_crop(
        self,
        image_path: Path,
        *,
        spatial: dict[str, Any] | None = None,
        target_resolution: int = 768,
        min_crop_px: int = 0,
        upscale_mode: str = "none",  # none | lanczos | bicubic | lanczos_if_below_target
        max_interior_text_ratio: float = 0.12,
        use_sam_hq: bool = False,
        re_score_fn: Callable[[Path], dict[str, float]] | None = None,
        device: str = "auto",
    ) -> dict[str, Any]:
        """Evaluate and stage a non-destructive Smart Crop proposal.

        `target_resolution` (default 768 for `illustration_2d`) is a target metadata/upscale
        reference — NEVER a mandatory minimum rejection threshold. Original crop resolution is
        preserved unless the user explicitly selects an `upscale_mode`.
        """
        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {image_path}")
        h, w = img_bgr.shape[:2]

        sp = spatial or self.analyze_regions(image_path, run_ocr=True, run_yolo=True, device=device)
        cx1, cy1, cx2, cy2 = [int(v) for v in sp["candidate_crop_xyxy"]]

        # Optional SAM-HQ refinement using candidate box prompt
        if use_sam_hq and (cx2 - cx1) > 64 and (cy2 - cy1) > 64:
            box_arg = f"{cx1},{cy1},{cx2},{cy2}"
            sres = self.runner.invoke(
                "sam-hq",
                path=str(image_path),
                device=device,
                extra_args=["--box", box_arg],
            )
            if sres.get("ok") and isinstance(sres.get("results"), list) and sres["results"]:
                mb = sres["results"][0].get("mask_bbox_xyxy")
                if isinstance(mb, list) and len(mb) == 4:
                    cx1, cy1, cx2, cy2 = [int(v) for v in mb]

        cw = max(0, cx2 - cx1)
        ch = max(0, cy2 - cy1)
        area_ratio = round((cw * ch) / float(max(1, w * h)), 4)
        trimmed_ratio = round(1.0 - area_ratio, 4)
        aspect = round(cw / float(max(1, ch)), 4)
        below_target = bool(target_resolution > 0 and min(cw, ch) < int(target_resolution))

        reasons_failed: list[str] = []
        if trimmed_ratio < 0.06:
            reasons_failed.append("no_meaningful_frame_trimmed")
        if min_crop_px > 0 and min(cw, ch) < int(min_crop_px):
            reasons_failed.append(f"crop_resolution_below_{min_crop_px}px ({cw}x{ch})")
        if not (0.33 <= aspect <= 3.0) or area_ratio < 0.20:
            reasons_failed.append(f"invalid_geometry (aspect={aspect}, area_ratio={area_ratio})")
        if float(sp["interior_text_ratio"]) > max_interior_text_ratio:
            reasons_failed.append(f"excess_interior_text ({sp['interior_text_ratio']})")
        for sbox in sp.get("subject_boxes") or []:
            if _box_cuts_subject([cx1, cy1, cx2, cy2], sbox, safety_px=12):
                reasons_failed.append("crop_severs_subject_box")
                break

        self.qa_dir.mkdir(parents=True, exist_ok=True)
        crop_bgr = img_bgr[cy1:cy2, cx1:cx2].copy() if (cw > 0 and ch > 0) else img_bgr.copy()
        out_w, out_h = cw, ch
        resize_method = "none"
        upscale_applied = False

        if cw > 0 and ch > 0 and target_resolution > 0 and upscale_mode != "none":
            should_upscale = (
                upscale_mode in ("lanczos", "bicubic")
                or (upscale_mode == "lanczos_if_below_target" and min(cw, ch) < int(target_resolution))
            )
            if should_upscale and min(cw, ch) > 0:
                scale = float(target_resolution) / float(min(cw, ch))
                if scale > 1.0 or upscale_mode in ("lanczos", "bicubic"):
                    out_w = max(1, int(round(cw * scale)))
                    out_h = max(1, int(round(ch * scale)))
                    interp = cv2.INTER_CUBIC if upscale_mode == "bicubic" else cv2.INTER_LANCZOS4
                    crop_bgr = cv2.resize(crop_bgr, (out_w, out_h), interpolation=interp)
                    resize_method = "bicubic" if upscale_mode == "bicubic" else "lanczos"
                    upscale_applied = (out_w > cw or out_h > ch)

        crop_tag = hashlib.sha256(f"{image_path}:{cx1},{cy1},{cx2},{cy2}:{resize_method}".encode("utf-8")).hexdigest()[:12]
        staged_crop_path = self.qa_dir / f"{image_path.stem}_{crop_tag}_crop.png"
        preview_path = self.qa_dir / f"{image_path.stem}_{crop_tag}_preview.png"

        re_scores: dict[str, float] = {}
        if not reasons_failed and cw > 0 and ch > 0:
            cv2.imwrite(str(staged_crop_path), crop_bgr)
            if re_score_fn is not None:
                re_scores = re_score_fn(staged_crop_path)
                if re_scores.get("ui_screenshot", 0.0) >= 0.15 or re_scores.get("illustration", 1.0) < 0.80:
                    reasons_failed.append(f"closed_loop_rescore_rejected ({re_scores})")

        eligible = len(reasons_failed) == 0
        if eligible:
            vis = img_bgr.copy()
            cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (40, 220, 100), max(2, w // 320))
            cv2.imwrite(str(preview_path), vis)

        return {
            "eligible": eligible,
            "crop_xyxy": [cx1, cy1, cx2, cy2],
            "crop_width": out_w,
            "crop_height": out_h,
            "original_crop_size": [cw, ch],
            "target_resolution": int(target_resolution),
            "below_target_resolution": below_target,
            "upscale_mode": upscale_mode,
            "upscale_applied": upscale_applied,
            "resize_method": resize_method,
            "orig_width": w,
            "orig_height": h,
            "area_ratio": area_ratio,
            "trimmed_ratio": trimmed_ratio,
            "aspect_ratio": aspect,
            "interior_text_ratio": sp["interior_text_ratio"],
            "re_scores": re_scores,
            "reasons_failed": reasons_failed,
            "staged_crop_path": str(staged_crop_path) if staged_crop_path.is_file() else None,
            "preview_box_path": str(preview_path) if preview_path.is_file() else None,
        }
