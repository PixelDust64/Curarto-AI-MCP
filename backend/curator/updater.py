"""Automatic manager and updater for scraping engines (gallery-dl, yt-dlp, playwright + Firefox).

Scrapers change frequently as social/art sites update their DOM and APIs.
Supports policies: always | daily | weekly | never
Channels:
  - stable: PyPI packages (gallery-dl, yt-dlp, playwright + `playwright install firefox`)
  - nightly: active upstream git for gallery-dl (git+https://codeberg.org/mikf/gallery-dl.git) + PyPI for others
"""
from __future__ import annotations

import importlib.metadata as md
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .alerts import Alerts
from .config import Settings
from .db import Database, now_iso
from .events import EventBus

CODEBERG_GALLERY_DL = "gallery-dl @ git+https://codeberg.org/mikf/gallery-dl.git"
DEFAULT_SCRAPER_PACKAGES = ("gallery-dl", "yt-dlp", "playwright")

POLICY_DELTAS = {
    "always": timedelta(seconds=0),
    "daily": timedelta(days=1),
    "weekly": timedelta(days=7),
}


def installed_version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def detect_playwright_firefox() -> str | None:
    """Return the installed Playwright Firefox build folder (e.g. 'firefox-1572') if present."""
    custom = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    candidates: list[Path] = []
    if custom and custom != "0":
        candidates.append(Path(custom).expanduser())
    candidates.append(Path.home() / ".cache" / "ms-playwright")
    for base in candidates:
        if not base.exists():
            continue
        ff_dirs = sorted(base.glob("firefox-*"), reverse=True)
        for d in ff_dirs:
            if (d / "firefox" / "firefox").exists() or (d / "firefox" / "firefox.exe").exists():
                return d.name
    return None


class ToolUpdater:
    def __init__(self, settings: Settings, db: Database, bus: EventBus, alerts: Alerts):
        self.settings = settings
        self.db = db
        self.bus = bus
        self.alerts = alerts
        self._lock = threading.Lock()
        self._updating = False

    def _managed_packages(self) -> list[str]:
        configured = list(self.settings.get("tools.packages", list(DEFAULT_SCRAPER_PACKAGES)) or [])
        out: list[str] = []
        for p in [*configured, *DEFAULT_SCRAPER_PACKAGES]:
            if p and p not in out:
                out.append(p)
        return out

    def status(self) -> dict[str, Any]:
        pkgs = self._managed_packages()
        rows = {r["name"]: r for r in self.db.query("SELECT * FROM tool_versions")}
        items = []
        for name in pkgs:
            ver = installed_version(name)
            rec = rows.get(name, {})
            if name == "gallery-dl":
                upstream = "https://codeberg.org/mikf/gallery-dl"
            elif name == "playwright":
                ff_rev = detect_playwright_firefox()
                upstream = f"PyPI + Firefox ({ff_rev})" if ff_rev else "PyPI + Firefox (browser missing)"
            else:
                upstream = "PyPI"
            items.append({
                "name": name,
                "installed_version": ver,
                "recorded_version": rec.get("version"),
                "checked_at": rec.get("checked_at"),
                "status": rec.get("status") or ("installed" if ver else "missing"),
                "message": rec.get("message") or "",
                "upstream": upstream,
            })
        return {
            "updating": self._updating,
            "policy": self.settings.get("tools.update_policy", "always"),
            "channel": self.settings.get("tools.channel", "stable"),
            "tools": items,
        }

    def should_update_on_startup(self) -> bool:
        if os.environ.get("CURATOR_SKIP_TOOL_UPDATE") == "1":
            return False
        policy = str(self.settings.get("tools.update_policy", "always")).lower()
        if policy == "never":
            self._sync_installed_only()
            return False
        if policy == "always":
            return True
        delta = POLICY_DELTAS.get(policy, timedelta(days=1))
        rows = self.db.query("SELECT checked_at FROM tool_versions WHERE checked_at IS NOT NULL")
        if not rows:
            return True
        try:
            latest = max(datetime.fromisoformat(r["checked_at"]) for r in rows)
            if latest.tzinfo is None:
                latest = latest.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - latest) >= delta
        except Exception:
            return True

    def _sync_installed_only(self) -> None:
        for pkg in self._managed_packages():
            ver = installed_version(pkg)
            self.db.execute(
                """
                INSERT INTO tool_versions(name, version, checked_at, status, message)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET version=excluded.version
                """,
                (pkg, ver, now_iso(), "installed" if ver else "missing", ""),
            )

    def start_background_check(self) -> None:
        self._sync_installed_only()
        if not self.should_update_on_startup():
            return
        t = threading.Thread(target=self.update_now, kwargs={"reason": "startup"}, daemon=True)
        t.start()

    def _pip_upgrade_cmd(self, spec: str) -> list[str]:
        if os.environ.get("CURATOR_ACTIVE_BACKEND") == "uv" and shutil.which("uv"):
            return ["uv", "pip", "install", "--python", sys.executable, "--upgrade", spec]
        return [sys.executable, "-m", "pip", "install", "--upgrade", "--upgrade-strategy", "only-if-needed", spec]

    def update_now(
        self,
        channel: str | None = None,
        reason: str = "manual",
        package: str | None = None,
    ) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            return self.status()
        self._updating = True
        self.bus.publish("tools", {"updating": True, "reason": reason})
        try:
            ch = (channel or self.settings.get("tools.channel", "stable")).lower()
            all_pkgs = self._managed_packages()
            pkgs = [package] if (package and package in all_pkgs) else all_pkgs
            for pkg in pkgs:
                before = installed_version(pkg)
                spec = CODEBERG_GALLERY_DL if (pkg == "gallery-dl" and ch == "nightly") else pkg
                cmd = self._pip_upgrade_cmd(spec)
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    after = installed_version(pkg)
                    if proc.returncode == 0:
                        browser_note = ""
                        # Ensure Playwright's headless Firefox binary matches the installed playwright version
                        if pkg == "playwright":
                            ff_before = detect_playwright_firefox()
                            if before != after or not ff_before or reason == "manual":
                                bproc = subprocess.run(
                                    [sys.executable, "-m", "playwright", "install", "firefox"],
                                    capture_output=True,
                                    text=True,
                                    timeout=300,
                                )
                                ff_after = detect_playwright_firefox()
                                if bproc.returncode == 0 and ff_after:
                                    browser_note = f" · {ff_after}"
                                elif bproc.returncode != 0:
                                    berr = (bproc.stderr or bproc.stdout or "firefox install failed").strip().splitlines()[-1][:120]
                                    browser_note = f" · firefox warn: {berr}"
                            elif ff_before:
                                browser_note = f" · {ff_before}"

                        msg = (
                            f"Updated ({before or 'new'} -> {after}{browser_note})"
                            if before != after
                            else f"Up to date ({after}{browser_note})"
                        )
                        self.db.execute(
                            """
                            INSERT INTO tool_versions(name, version, checked_at, status, message)
                            VALUES (?, ?, ?, 'ok', ?)
                            ON CONFLICT(name) DO UPDATE SET
                              version=excluded.version, checked_at=excluded.checked_at,
                              status='ok', message=excluded.message
                            """,
                            (pkg, after, now_iso(), msg),
                        )
                    else:
                        err = (proc.stderr or proc.stdout or "unknown error").strip().splitlines()[-1][:240]
                        self.db.execute(
                            """
                            INSERT INTO tool_versions(name, version, checked_at, status, message)
                            VALUES (?, ?, ?, 'warning', ?)
                            ON CONFLICT(name) DO UPDATE SET
                              version=COALESCE(excluded.version, tool_versions.version),
                              checked_at=excluded.checked_at, status='warning', message=excluded.message
                            """,
                            (pkg, before, now_iso(), err),
                        )
                        if not before:
                            self.alerts.raise_(
                                "tool_missing",
                                f"Could not install/update {pkg}: {err}",
                                level="warning",
                            )
                except Exception as exc:
                    self.db.execute(
                        """
                        INSERT INTO tool_versions(name, version, checked_at, status, message)
                        VALUES (?, ?, ?, 'warning', ?)
                        ON CONFLICT(name) DO UPDATE SET checked_at=excluded.checked_at, status='warning', message=excluded.message
                        """,
                        (pkg, before, now_iso(), str(exc)[:240]),
                    )
        finally:
            self._updating = False
            self._lock.release()
            st = self.status()
            self.bus.publish("tools", st)
        return st
