"""Layout de pastas do workspace (ver plano v2, seção 2)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from .config import Settings

BUNDLED_PREFLY_DIR = Path(__file__).resolve().parent / "bundled_models" / "prefly"

SUBDIRS = {
    "config": "settings.yaml, platforms.yaml, and per-job gallery-dl configs",
    "config/gallery-dl": "generated gallery-dl configs per job item",
    "secrets/cookies": "per-platform session cookie files (chmod 600)",
    "db": "SQLite WAL database (curator.db)",
    "archives": "incremental download archives (gallery-dl and booru adapters)",
    "sandbox": "isolated temporary staging area per job",
    "captures": "raw stdout/stderr execution logs and block diagnostics per job",
    "annotations": "detections, masks, and human labels (vision stages)",
    "state": "global dataset state summaries and hardware benchmarks",
    "subsets": "named dataset subsets and exportable manifests",
    "cache/thumbs": "cached WebP thumbnails",
    "exports": "exported dataset packages",
    "logs": "server logs",
    "models": "local model weights",
    "tools": "external tool repositories (e.g. RedRocket Hydra)",
}


class Workspace:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.workspace

    def ensure(self) -> None:
        for sub, desc in SUBDIRS.items():
            d = self.root / sub
            d.mkdir(parents=True, exist_ok=True)
            readme = d / "README.txt"
            if not readme.exists() and "/" not in sub:
                readme.write_text(desc + "\n", encoding="utf-8")
        self.library.mkdir(parents=True, exist_ok=True)
        self.settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root / "secrets", 0o700)
        except OSError:
            pass
        if not self.settings.file.exists():
            self.settings.save()
        # Seed bundled Pre-Fly trained heads (~1.9 MB) into fresh workspaces without overwriting user-retrained weights
        if BUNDLED_PREFLY_DIR.is_dir():
            target_prefly = self.root / "models" / "classification" / "prefly"
            target_prefly.mkdir(parents=True, exist_ok=True)
            for ckpt in BUNDLED_PREFLY_DIR.glob("slop_multiclass_*.pt"):
                dst = target_prefly / ckpt.name
                if not dst.exists():
                    shutil.copy2(ckpt, dst)

    def p(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    @property
    def library(self) -> Path:
        return self.settings.library_dir

    def job_dir(self, kind: str, job_id: str) -> Path:
        d = self.root / kind / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d
