"""Configuração do curator.

Ordem de precedência: variáveis de ambiente > workspace/config/settings.yaml > padrões.
O banco/cache e a biblioteca de mídia podem ficar em discos diferentes
(ex.: banco no ext4 e mídia em /mnt/Linux).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS: dict[str, Any] = {
    "server": {"host": "127.0.0.1", "port": 7870},
    "paths": {
        # vazio = dentro do workspace
        "library": "",
        "db": "",
    },
    "jobs": {
        "max_parallel_items": 3,       # itens simultâneos no total
        "default_max_retries": 3,
    },
    "tools": {
        "update_policy": "always",     # always | daily | weekly | never
        "channel": "stable",           # stable (PyPI) | nightly (git Codeberg)
        "packages": ["gallery-dl", "yt-dlp", "playwright"],
    },
    "collect": {
        "user_agent": "curator/0.1 (dataset curation; contact: local user)",
        "write_metadata": True,
    },
    "disclaimer": {
        "accepted": False,
        "accepted_at": None,
    },
    "hardware": {
        "disabled_gpus": [],
        "allow_cpu_inference": False,
    },
    "concurrency": {
        "cpu_workers": 4,
        "gpu_preferred": True,
        "ram_reserve_mb": 512,
    },
    "prefly": {
        "batch_size": 64,
    },
    "curation": {
        "default_profile": "illustration_2d",
        "profiles": {
            "illustration_2d": {
                "target_resolution": 768,
                "min_crop_px": 0,
                "upscale_mode": "none",  # none | lanczos | bicubic | lanczos_if_below_target
                "min_resolution_px": 0,
                "min_quality_score": 0.0,
                "tau_low": 0.38,
                "tau_high": 0.68,
                "ood_min_activation": 0.28,
                "max_interior_text_ratio": 0.12,
                "allow_meme_with_illustration": True,
            },
            "photography_irl": {
                "target_resolution": 768,
                "min_crop_px": 0,
                "upscale_mode": "none",
                "min_resolution_px": 0,
                "min_quality_score": 0.0,
                "tau_low": 0.38,
                "tau_high": 0.68,
                "ood_min_activation": 0.28,
                "max_interior_text_ratio": 0.12,
                "allow_meme_with_illustration": False,
            },
            "mixed_multimodal": {
                "target_resolution": 768,
                "min_crop_px": 0,
                "upscale_mode": "none",
                "min_resolution_px": 0,
                "min_quality_score": 0.0,
                "tau_low": 0.35,
                "tau_high": 0.65,
                "ood_min_activation": 0.25,
                "max_interior_text_ratio": 0.15,
                "allow_meme_with_illustration": True,
            },
        },
        "small_artifact_filter": {
            "enabled": False,
            "min_dimension_px": 128,
            "min_area_px": 16384,
            "exempt_relevant": True,
        },
        "retention": {
            "enabled": False,
            "meme_retention_days": 30,
            "discard_phash_max_dist": 6,
            "allow_delete": False,
        },
    },
}


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Settings:
    def __init__(self, workspace: Path | None = None):
        ws = workspace or Path(os.environ.get("CURATOR_WORKSPACE") or (ROOT / "workspace"))
        self.workspace = ws.expanduser().resolve()
        self.file = self.workspace / "config" / "settings.yaml"
        self.data: dict[str, Any] = copy.deepcopy(DEFAULTS)
        self.reload()

    def reload(self) -> None:
        loaded: dict[str, Any] = {}
        if self.file.exists():
            loaded = yaml.safe_load(self.file.read_text(encoding="utf-8")) or {}
        self.data = _deep_merge(DEFAULTS, loaded)

    def save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(yaml.safe_dump(self.data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    def update(self, patch: dict[str, Any]) -> None:
        self.data = _deep_merge(self.data, patch)
        self.save()

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    # Caminhos -------------------------------------------------------------
    def _path(self, key: str, fallback: Path) -> Path:
        env = os.environ.get(f"CURATOR_{key.upper()}_PATH")
        raw = env or self.get(f"paths.{key}") or ""
        return Path(raw).expanduser().resolve() if raw else fallback

    @property
    def library_dir(self) -> Path:
        return self._path("library", self.workspace / "library")

    @property
    def db_path(self) -> Path:
        return self._path("db", self.workspace / "db") / "curator.db"
