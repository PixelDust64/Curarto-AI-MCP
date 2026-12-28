"""Unit tests for environment validation, installer scripts syntax/permissions, and DB self-repair."""
from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"

import bootstrap  # noqa: E402
from curator.app import create_app  # noqa: E402
from curator.config import Settings  # noqa: E402
from curator.workspace import SUBDIRS, Workspace  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "rel_script",
    [
        "install.sh",
        "run.sh",
        "repair.sh",
        "stop.sh",
        "scripts/env.sh",
    ],
)
def test_shell_scripts_exist_executable_and_valid_syntax(rel_script: str) -> None:
    script_path = ROOT / rel_script
    assert script_path.is_file(), f"Missing script: {script_path}"
    if os.name != "nt":
        assert os.access(script_path, os.X_OK), f"Script is not executable (+x): {script_path}"
    bash = shutil.which("bash")
    if bash:
        proc = subprocess.run([bash, "-n", str(script_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Bash syntax error in {rel_script}: {proc.stderr}"


def test_environment_manifests_valid() -> None:
    env_yml = ROOT / "environment.yml"
    req_txt = ROOT / "requirements.txt"
    assert env_yml.is_file()
    assert req_txt.is_file()

    parsed = yaml.safe_load(env_yml.read_text(encoding="utf-8"))
    assert parsed["name"] == "curator"
    assert "conda-forge" in parsed["channels"]
    deps_str = " ".join(str(d) for d in parsed["dependencies"])
    assert "python=3.11" in deps_str
    assert "libvips" in deps_str

    reqs = [
        ln.strip() for ln in req_txt.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert any(r.startswith("fastapi") for r in reqs)
    assert "gallery-dl" in reqs
    assert "yt-dlp" in reqs


def test_bootstrap_inspect_environment_all_ready() -> None:
    report = bootstrap.inspect_environment()
    assert report["ready"] is True, f"Environment not fully ready: {report}"
    expected_groups = {
        "core",
        "scrapers",
        "torch",
        "models",
        "hydra_runtime",
        "vision_annotation",
        "onnxruntime",
    }
    assert set(report["groups"].keys()) == expected_groups
    for gname, gstatus in report["groups"].items():
        assert gstatus["ok"] is True, f"Dependency group '{gname}' failed check: {gstatus}"


def test_sqlite_database_integrity_and_corrupt_quarantine(tmp_path: Path) -> None:
    # 1. Healthy DB passes check
    good_db = tmp_path / "good" / "curator.db"
    good_db.parent.mkdir(parents=True)
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    res_ok = bootstrap.repair_database(good_db)
    assert res_ok["ok"] is True and res_ok["status"] == "ok"
    assert good_db.exists()

    # 2. Corrupted DB is automatically quarantined with manifest without crashing
    bad_db = tmp_path / "bad" / "curator.db"
    bad_db.parent.mkdir(parents=True)
    bad_db.write_bytes(b"NOT A VALID SQLITE3 HEADER" * 20)

    res_bad = bootstrap.repair_database(bad_db)
    assert res_bad["ok"] is False
    assert not bad_db.exists()
    qdir = Path(res_bad["quarantined_to"])
    assert (qdir / "curator.db").exists()
    assert (qdir / "manifest.json").exists()


def test_workspace_isolation_and_secret_permissions(tmp_path: Path) -> None:
    ws_root = tmp_path / "isolated_ws"
    settings = Settings(ws_root)
    ws = Workspace(settings)
    ws.ensure()

    for sub in SUBDIRS:
        assert (ws_root / sub).is_dir(), f"Missing isolated workspace dir: {sub}"

    if os.name != "nt":
        mode = stat.S_IMODE((ws_root / "secrets").stat().st_mode)
        assert mode == 0o700, f"Expected 0700 on secrets dir, got {oct(mode)}"

    app = create_app(ws_root)
    with TestClient(app) as client:
        env_resp = client.get("/api/environment")
        assert env_resp.status_code == 200
        assert env_resp.json()["ready"] is True
