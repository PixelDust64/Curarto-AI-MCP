"""Automated tests for OpenAPI schema, agent capability manifest, and headless CLI execution."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"

from curator.app import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_openapi_schema_and_swagger_docs_endpoints(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        schema_resp = client.get("/openapi.json")
        assert schema_resp.status_code == 200
        schema = schema_resp.json()
        assert schema["info"]["title"] == "curator API"
        for required_path in (
            "/api/health",
            "/api/agent/manifest",
            "/api/dashboard",
            "/api/classify",
            "/api/jobs/collect",
            "/api/platforms",
            "/api/assets",
            "/api/subsets",
        ):
            assert required_path in schema["paths"], f"Missing {required_path} in OpenAPI schema"

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200


def test_agent_manifest_contract(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        resp = client.get("/api/agent/manifest")
        assert resp.status_code == 200
        data = resp.json()
        assert data["headless"] is True
        assert data["safety_rules"]["never_bypass_captcha"] is True
        assert "needs_action" in data["job_state_machine"]["human_gate_states"]
        cap_ids = {c["id"] for c in data["capabilities"]}
        assert {"collect.classify", "jobs.create_collect", "assets.list", "system.environment"} <= cap_ids


def test_headless_cli_status_and_classify(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "backend"), "CURATOR_SKIP_TOOL_UPDATE": "1"}

    # 1. Headless status JSON
    p_status = subprocess.run(
        [sys.executable, "-m", "curator", "status", "--workspace", str(tmp_path / "cli_ws")],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert p_status.returncode == 0, p_status.stderr
    status_json = json.loads(p_status.stdout)
    assert status_json["ok"] is True
    assert "hardware" in status_json and "tools" in status_json

    # 2. Headless URL classification JSON
    p_cls = subprocess.run(
        [
            sys.executable,
            "-m",
            "curator",
            "classify",
            "https://x.com/some_artist https://www.pexels.com/search/portrait/ https://cara.app/illustrator",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
    )
    assert p_cls.returncode == 0, p_cls.stderr
    cls_json = json.loads(p_cls.stdout)
    assert cls_json["total"] == 3
    assert set(cls_json["by_platform"].keys()) == {"x", "pexels", "cara"}
