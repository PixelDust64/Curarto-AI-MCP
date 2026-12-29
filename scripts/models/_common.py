"""Shared CLI helpers for standalone model endpoint scripts in scripts/models/."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _resolve_workspace_dir() -> Path:
    env_ws = os.environ.get("CURATOR_WORKSPACE", "").strip()
    if env_ws:
        return Path(env_ws).expanduser()
    dotenv = ROOT / ".env"
    if dotenv.is_file():
        for raw_line in dotenv.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if line.startswith("CURATOR_WORKSPACE="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return Path(val).expanduser()
    return ROOT / "workspace"


WORKSPACE_DIR = _resolve_workspace_dir()
MODELS_DIR = WORKSPACE_DIR / "models"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif", ".avif"}

# Avoid noisy matplotlib cache warnings in restricted environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-curator")


def collect_images(target: str | Path, recursive: bool = False, limit: int = 0) -> list[Path]:
    p = Path(target)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"Path not found: {p}")
    it = p.rglob("*") if recursive else p.iterdir()
    files = sorted(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
    return files[:limit] if limit > 0 else files


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("input", help="Path to an image file or directory of images")
    ap.add_argument("-r", "--recursive", action="store_true", help="Scan directories recursively")
    ap.add_argument("--limit", type=int, default=0, help="Max images to process (0 = all)")
    ap.add_argument("--json", action="store_true", help="Print structured JSON output")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    return ap


def resolve_device(req: str = "auto") -> str:
    if req in ("cuda", "cpu"):
        return req
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def emit_output(results: list[dict[str, Any]], as_json: bool) -> None:
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    for r in results:
        print(f"=== {r['file']} ===")
        for k, v in r.items():
            if k != "file":
                print(f"  {k}: {v}")
