"""Watermark detection + patch-based LaMa inpainting QA preview service.

Generates non-destructive side-by-side previews (`*_boxes.png` and `*_cleaned.png`)
in `workspace/sandbox/watermark_qa/` without modifying original Library files.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import threading
from pathlib import Path
from typing import Any

from .db import Database, now_iso
from .workspace import Workspace

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class WatermarkQAManager:
    def __init__(self, ws: Workspace, db: Database):
        self.ws = ws
        self.db = db
        self.qa_dir = ws.p("sandbox", "watermark_qa")
        self.backup_dir = ws.p("sandbox", "watermark_backups")
        self.manifest_file = self.qa_dir / "manifest.json"
        self._lock = threading.Lock()
        self._yolo = None
        self._lama_sess = None
        self._lama_gpu_model = None
        self._lama_device = "cpu"
        self._lama_backend = "none"
        self._lama_fallback_reason = ""
        self._apply_state: dict[str, Any] = {
            "status": "idle",
            "processed": 0,
            "total": 0,
            "detected_count": 0,
            "cleaned_count": 0,
            "skipped_no_wm": 0,
            "errors": 0,
            "output_mode": "derived_folder",
            "output_root": "",
            "lama_backend": "none",
            "lama_fallback_reason": "",
            "started_at": None,
            "finished_at": None,
            "error": None,
        }

    def _ensure_models(self):
        with self._lock:
            if self._yolo is None:
                from ultralytics import YOLO
                yolo_path = self.ws.p("models", "detection", "yolo11x_watermark.pt")
                if not yolo_path.exists():
                    raise FileNotFoundError(f"Watermark detector not found: {yolo_path}")
                self._yolo = YOLO(str(yolo_path))
            if self._lama_gpu_model is None and self._lama_sess is None:
                import torch

                ts_path = self.ws.p("models", "inpainting", "lama", "big-lama.pt")
                if torch.cuda.is_available() and ts_path.is_file():
                    try:
                        self._lama_gpu_model = torch.jit.load(str(ts_path), map_location="cuda").eval()
                        self._lama_device = "cuda"
                        self._lama_backend = "cuda_torchscript"
                        self._lama_fallback_reason = ""
                    except Exception as exc:
                        self._lama_gpu_model = None
                        self._lama_fallback_reason = f"big-lama.pt CUDA load failed: {exc}"
                elif not torch.cuda.is_available():
                    self._lama_fallback_reason = "CUDA unavailable; using CPU ONNX fallback"
                else:
                    self._lama_fallback_reason = f"big-lama.pt not found at {ts_path}; using CPU ONNX fallback"

                if self._lama_gpu_model is None:
                    import onnxruntime as ort
                    lama_path = self.ws.p("models", "inpainting", "lama", "inpainting_lama_2025jan.onnx")
                    if not lama_path.exists():
                        raise FileNotFoundError(f"LaMa model not found: {lama_path}")
                    self._lama_sess = ort.InferenceSession(str(lama_path), providers=["CPUExecutionProvider"])
                    self._lama_device = "cpu"
                    self._lama_backend = "cpu_onnx"
            self._apply_state["lama_backend"] = self._lama_backend
            self._apply_state["lama_fallback_reason"] = self._lama_fallback_reason
        return self._yolo, (self._lama_gpu_model or self._lama_sess)

    def _run_lama_patch(self, inp_img, inp_msk):
        if self._lama_gpu_model is not None:
            import numpy as np
            import torch

            with torch.inference_mode():
                t_img = torch.from_numpy(np.ascontiguousarray(inp_img)).to(self._lama_device)
                t_msk = torch.from_numpy(np.ascontiguousarray(inp_msk)).to(self._lama_device)
                out_t = self._lama_gpu_model(t_img, t_msk)[0]
                out_np = out_t.detach().float().cpu().numpy()
                if float(out_np.max()) <= 1.5:
                    out_np = out_np * 255.0
                return out_np
        return self._lama_sess.run(None, {"image": inp_img, "mask": inp_msk})[0][0]

    @staticmethod
    def _write_image(path: Path, img) -> None:
        import cv2

        if path.suffix.lower() == ".png":
            cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        else:
            cv2.imwrite(str(path), img)

    def list_previews(self) -> dict[str, Any]:
        if not self.manifest_file.exists():
            return {"items": []}
        try:
            return json.loads(self.manifest_file.read_text(encoding="utf-8"))
        except Exception:
            return {"items": []}

    def resolve_file(self, filename: str) -> Path:
        safe_name = Path(filename).name
        p = self.qa_dir / safe_name
        if not p.is_file():
            raise FileNotFoundError(safe_name)
        return p

    def list_directories(self) -> dict[str, Any]:
        """Discover image directories inside `library/raw/` (up to depth 3) for user selection."""
        raw_root = self.ws.library / "raw"
        dirs: list[dict[str, Any]] = []
        if raw_root.is_dir():
            # Collect platform/author and platform/author/subset_* folders containing images
            candidates: set[Path] = set()
            for p in raw_root.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    candidates.add(p.parent)
            for d in sorted(candidates):
                rel = str(d.relative_to(raw_root))
                img_count = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
                dirs.append({
                    "rel_path": rel,
                    "abs_path": str(d),
                    "image_count": img_count,
                })
        return {"raw_root": str(raw_root), "directories": dirs}

    def apply_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._apply_state)

    def _process_single_image(self, src_path: Path, *, conf: float, pad: int, yolo, sess):
        import cv2
        import numpy as np

        img_bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return None
        h, w = img_bgr.shape[:2]
        preds = yolo.predict(str(src_path), conf=float(conf), verbose=False)[0]

        mask = np.zeros((h, w), dtype=np.uint8)
        vis = img_bgr.copy()
        boxes: list[dict[str, Any]] = []
        for b in preds.boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
            bconf = float(b.conf[0])
            boxes.append({"conf": round(bconf, 3), "xyxy": [x1, y1, x2, y2]})
            mx1, my1 = max(0, x1 - pad), max(0, y1 - pad)
            mx2, my2 = min(w, x2 + pad), min(h, y2 + pad)
            mask[my1:my2, mx1:mx2] = 255
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), max(2, w // 400))
            cv2.putText(
                vis, f"wm {bconf:.2f}", (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1600), (0, 0, 255), 2,
            )

        clean = img_bgr.copy()
        if boxes:
            num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)
            for lbl in range(1, num_labels):
                bx, by, bw, bh, _ = stats[lbl]
                cx, cy = bx + bw // 2, by + bh // 2
                side = max(512, max(bw, bh) + 128)
                px1 = max(0, min(w - side, cx - side // 2))
                py1 = max(0, min(h - side, cy - side // 2))
                px2 = min(w, px1 + side)
                py2 = min(h, py1 + side)

                patch_img = clean[py1:py2, px1:px2]
                patch_msk = mask[py1:py2, px1:px2]
                ph, pw = patch_img.shape[:2]

                inp_img = cv2.resize(patch_img, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                inp_img = np.transpose(inp_img[:, :, ::-1], (2, 0, 1))[None, ...]
                inp_msk = cv2.resize(patch_msk, (512, 512), interpolation=cv2.INTER_NEAREST)
                inp_msk = (inp_msk > 0).astype(np.float32)[None, None, ...]

                out = self._run_lama_patch(inp_img, inp_msk)
                out_rgb = np.clip(np.transpose(out, (1, 2, 0)), 0, 255).astype(np.uint8)
                out_bgr = cv2.resize(out_rgb[:, :, ::-1], (pw, ph), interpolation=cv2.INTER_CUBIC)

                m_bool = patch_msk > 0
                patch_out = clean[py1:py2, px1:px2]
                patch_out[m_bool] = out_bgr[m_bool]

        return {"img_bgr": img_bgr, "vis": vis, "clean": clean, "boxes": boxes, "w": w, "h": h}

    def run_preview(
        self,
        *,
        paths: list[str] | None = None,
        directories: list[str] | None = None,
        author: str | None = None,
        limit: int = 6,
        conf: float = 0.15,
        pad: int = 22,
    ) -> dict[str, Any]:
        import cv2

        yolo, sess = self._ensure_models()
        self.qa_dir.mkdir(parents=True, exist_ok=True)

        targets: list[tuple[int | None, Path]] = []
        raw_inputs = list(directories or []) + list(paths or [])
        if raw_inputs:
            dir_files: list[Path] = []
            for raw in raw_inputs:
                p = Path(raw.strip())
                if not p.is_absolute():
                    p = (self.ws.library / "raw" / raw.strip()).resolve()
                if p.is_file():
                    targets.append((None, p))
                elif p.is_dir():
                    for f in sorted(p.rglob("*")):
                        if f.is_file() and f.suffix.lower() in IMG_EXTS:
                            dir_files.append(f)
            if dir_files and len(targets) < limit:
                # Sample across selected directories so preview is representative
                rng = random.Random(42)
                if len(dir_files) > (limit - len(targets)):
                    dir_files = rng.sample(dir_files, limit - len(targets))
                for f in dir_files:
                    targets.append((None, f))
        elif author:
            rows = self.db.query(
                """
                SELECT a.id, a.path
                FROM assets a
                JOIN asset_origins ao ON ao.asset_id = a.id
                WHERE a.status = 'active' AND a.media_type = 'image' AND ao.author LIKE ?
                ORDER BY a.id ASC
                LIMIT ?
                """,
                (f"%{author.strip()}%", max(1, min(30, int(limit)))),
            )
            for r in rows:
                p = Path(r["path"])
                if p.is_file():
                    targets.append((int(r["id"]), p))
        else:
            rows = self.db.query(
                "SELECT id, path FROM assets WHERE status='active' AND media_type='image' ORDER BY id DESC LIMIT ?",
                (max(1, min(30, int(limit))),),
            )
            for r in rows:
                p = Path(r["path"])
                if p.is_file():
                    targets.append((int(r["id"]), p))

        if not targets:
            raise ValueError("No valid images found for preview.")

        results: list[dict[str, Any]] = []
        for idx, (aid, src_path) in enumerate(targets[:limit], start=1):
            proc = self._process_single_image(src_path, conf=conf, pad=pad, yolo=yolo, sess=sess)
            if not proc:
                continue

            tag = f"qa_{idx:02d}_{aid or 'file'}"
            orig_name = f"{tag}_orig.png"
            boxes_name = f"{tag}_boxes.png"
            clean_name = f"{tag}_cleaned.png"

            self._write_image(self.qa_dir / orig_name, proc["img_bgr"])
            self._write_image(self.qa_dir / boxes_name, proc["vis"])
            self._write_image(self.qa_dir / clean_name, proc["clean"])

            results.append({
                "key": tag,
                "asset_id": aid,
                "name": src_path.name,
                "source_path": str(src_path),
                "width": proc["w"],
                "height": proc["h"],
                "boxes": proc["boxes"],
                "orig_url": f"/api/watermark/file/{orig_name}",
                "boxes_url": f"/api/watermark/file/{boxes_name}",
                "cleaned_url": f"/api/watermark/file/{clean_name}",
            })

        payload = {
            "items": results,
            "conf": conf,
            "pad": pad,
            "lama_backend": self._lama_backend,
            "lama_fallback_reason": self._lama_fallback_reason,
        }
        self.manifest_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    def start_apply_directories(
        self,
        *,
        directories: list[str],
        conf: float = 0.15,
        pad: int = 22,
        output_mode: str = "derived_folder",  # derived_folder | in_place_with_backup
        sample_count: int = 6,
        recursive: bool = True,
        max_images: int = 0,
    ) -> dict[str, Any]:
        """Apply watermark removal across selected directories and stage visual QA samples."""
        if not directories:
            raise ValueError("Select at least one directory.")
        if output_mode not in ("derived_folder", "in_place_with_backup"):
            raise ValueError("output_mode must be 'derived_folder' or 'in_place_with_backup'.")

        with self._lock:
            if self._apply_state["status"] == "running":
                return dict(self._apply_state)

        files: list[Path] = []
        seen: set[Path] = set()
        for raw in directories:
            d = Path(raw.strip())
            if not d.is_absolute():
                d = (self.ws.library / "raw" / raw.strip()).resolve()
            if not d.is_dir():
                continue
            it = d.rglob("*") if recursive else d.glob("*")
            for f in sorted(it):
                if f.is_file() and f.suffix.lower() in IMG_EXTS and f not in seen:
                    seen.add(f)
                    files.append(f)

        if max_images > 0:
            files = files[: int(max_images)]
        if not files:
            raise ValueError("No images found in selected directories.")

        out_root = self.ws.library / "derived" / "watermark_cleaned"
        with self._lock:
            self._apply_state = {
                "status": "running",
                "processed": 0,
                "total": len(files),
                "detected_count": 0,
                "cleaned_count": 0,
                "skipped_no_wm": 0,
                "errors": 0,
                "output_mode": output_mode,
                "output_root": str(out_root if output_mode == "derived_folder" else self.ws.library / "raw"),
                "started_at": now_iso(),
                "finished_at": None,
                "error": None,
            }

        t = threading.Thread(
            target=self._run_apply_worker,
            args=(files, conf, pad, output_mode, sample_count, out_root),
            daemon=True,
        )
        t.start()
        return self.apply_status()

    def _run_apply_worker(
        self,
        files: list[Path],
        conf: float,
        pad: int,
        output_mode: str,
        sample_count: int,
        out_root: Path,
    ) -> None:
        import cv2

        try:
            yolo, sess = self._ensure_models()
            self.qa_dir.mkdir(parents=True, exist_ok=True)
            raw_root = self.ws.library / "raw"
            qa_samples: list[dict[str, Any]] = []
            qa_fallback: list[dict[str, Any]] = []

            for idx, src in enumerate(files, start=1):
                try:
                    proc = self._process_single_image(src, conf=conf, pad=pad, yolo=yolo, sess=sess)
                    if not proc:
                        with self._lock:
                            self._apply_state["errors"] += 1
                            self._apply_state["processed"] = idx
                        continue

                    boxes = proc["boxes"]
                    if boxes:
                        with self._lock:
                            self._apply_state["detected_count"] += 1
                        if output_mode == "in_place_with_backup":
                            self.backup_dir.mkdir(parents=True, exist_ok=True)
                            try:
                                rel = src.relative_to(raw_root)
                            except ValueError:
                                rel = Path(src.name)
                            bkp = self.backup_dir / rel
                            bkp.parent.mkdir(parents=True, exist_ok=True)
                            if not bkp.exists():
                                shutil.copy2(str(src), str(bkp))
                            dest = src
                        else:
                            try:
                                rel = src.relative_to(raw_root)
                            except ValueError:
                                rel = Path(src.name)
                            dest = out_root / rel
                            dest.parent.mkdir(parents=True, exist_ok=True)

                        self._write_image(dest, proc["clean"])
                        # Copy matching .txt caption sidecar if derived
                        txt = src.with_suffix(".txt")
                        if dest != src and txt.is_file():
                            shutil.copy2(str(txt), str(dest.with_suffix(".txt")))

                        with self._lock:
                            self._apply_state["cleaned_count"] += 1

                        if len(qa_samples) < max(1, int(sample_count)):
                            qa_samples.append({"src": src, "dest": dest, "proc": proc})
                    else:
                        with self._lock:
                            self._apply_state["skipped_no_wm"] += 1
                        if len(qa_fallback) < 2:
                            qa_fallback.append({"src": src, "dest": src, "proc": proc})
                except Exception:
                    with self._lock:
                        self._apply_state["errors"] += 1
                finally:
                    with self._lock:
                        self._apply_state["processed"] = idx

            # Save representative QA samples from this batch for visual verification
            chosen = qa_samples or qa_fallback
            results: list[dict[str, Any]] = []
            for s_idx, item in enumerate(chosen, start=1):
                src_p = item["src"]
                p = item["proc"]
                hsh = hashlib.sha1(str(src_p).encode("utf-8")).hexdigest()[:6]
                tag = f"apply_{s_idx:02d}_{hsh}"
                orig_name = f"{tag}_orig.png"
                boxes_name = f"{tag}_boxes.png"
                clean_name = f"{tag}_cleaned.png"
                self._write_image(self.qa_dir / orig_name, p["img_bgr"])
                self._write_image(self.qa_dir / boxes_name, p["vis"])
                self._write_image(self.qa_dir / clean_name, p["clean"])
                results.append({
                    "key": tag,
                    "asset_id": None,
                    "name": src_p.name,
                    "source_path": str(src_p),
                    "cleaned_path": str(item["dest"]),
                    "width": p["w"],
                    "height": p["h"],
                    "boxes": p["boxes"],
                    "orig_url": f"/api/watermark/file/{orig_name}",
                    "boxes_url": f"/api/watermark/file/{boxes_name}",
                    "cleaned_url": f"/api/watermark/file/{clean_name}",
                })

            self.manifest_file.write_text(
                json.dumps({"items": results, "conf": conf, "pad": pad, "mode": "batch_apply_samples"}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            with self._lock:
                self._apply_state["status"] = "completed"
                self._apply_state["finished_at"] = now_iso()
        except Exception as exc:
            with self._lock:
                self._apply_state["status"] = "error"
                self._apply_state["error"] = str(exc)[:300]
                self._apply_state["finished_at"] = now_iso()
