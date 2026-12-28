"""Headless live integration test for X/Twitter cookie injection & profile media collection.

Loads secrets from `.env` (gitignored) and only runs when `CURATOR_RUN_LIVE_TESTS=1`.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@pytest.mark.skipif(
    os.environ.get("CURATOR_RUN_LIVE_TESTS") != "1",
    reason="Set CURATOR_RUN_LIVE_TESTS=1 to execute live network scraping test",
)
def test_headless_x_cookie_and_profile_collection(tmp_path: Path) -> None:
    os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"
    from curator.app import create_app

    cookie_file = Path(os.environ["CURATOR_TEST_X_COOKIE_FILE"])
    target_url = os.environ["CURATOR_TEST_X_TARGET_URL"]
    max_items = int(os.environ.get("CURATOR_TEST_X_MAX_ITEMS", "5"))
    delay_min = float(os.environ.get("CURATOR_TEST_X_DELAY_MIN", "1.0"))
    delay_max = float(os.environ.get("CURATOR_TEST_X_DELAY_MAX", "2.0"))

    assert cookie_file.is_file(), f"Cookie file missing: {cookie_file}"
    cookies_text = cookie_file.read_text(encoding="utf-8")

    ws_dir = tmp_path / "live_x_ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        # 1. Inject Netscape cookie via headless REST API
        cred_resp = client.post(
            "/api/credentials",
            json={
                "platform": "x",
                "name": "env-test-x-cookie",
                "cred_type": "cookies_file",
                "priority": 1,
                "cookies_text": cookies_text,
            },
        )
        assert cred_resp.status_code == 200, cred_resp.text
        cred = cred_resp.json()["credential"]
        assert cred["status"] == "valid", f"Cookie validation failed: {cred}"

        # 2. Verify URL classification
        cls = client.post("/api/classify", json={"text": target_url}).json()
        assert cls["total"] == 1
        assert cls["items"][0]["platform"] == "x"
        assert cls["items"][0]["kind"] == "profile"

        # 3. Start headless collection job
        job_resp = client.post(
            "/api/jobs/collect",
            json={
                "name": "Headless X Live Test",
                "urls": [target_url],
                "options": {
                    "max_items": max_items,
                    "use_archive": True,
                    "x_media_only": True,
                    "sleep_request": [delay_min, delay_max],
                },
            },
        )
        assert job_resp.status_code == 200, job_resp.text
        job_id = job_resp.json()["job"]["id"]

        # 4. Poll until terminal or human-gate state
        deadline = time.time() + 120
        job = {}
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()["job"]
            if job["status"] in ("completed", "failed", "cancelled", "needs_action", "paused"):
                break
            time.sleep(1.5)

        item = job["items"][0]
        capture = client.get(f"/api/jobs/{job_id}/items/{item['id']}/capture").text
        assets = client.get("/api/assets").json()
        alerts = client.get("/api/alerts").json()["alerts"]

        print("\n=== HEADLESS X LIVE TEST RESULT ===")
        print(json.dumps({
            "job_status": job["status"],
            "downloaded": job["downloaded"],
            "item_status": item["status"],
            "item_error": item.get("last_error"),
            "assets_total": assets["total"],
            "sample_assets": [
                {
                    "id": a["id"],
                    "author": a["primary_author"],
                    "dims": f"{a['width']}x{a['height']}",
                    "ext": a["ext"],
                }
                for a in assets["items"][:5]
            ],
            "open_alerts": alerts,
        }, indent=2, ensure_ascii=False))
        print("=== CAPTURE TAIL ===")
        print("\n".join(capture.splitlines()[-25:]))

        assert job["status"] == "completed", f"Job ended in {job['status']}: {item.get('last_error')}"
        assert assets["total"] >= 1, "Expected at least 1 downloaded media asset"
