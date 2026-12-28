"""Tests for Models & Environments catalog, External Providers CRUD/test, ArtStation, and English logs."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from curator.app import create_app
from curator.collect.classifier import classify_url


def test_artstation_classification_and_platform(tmp_path: Path):
    cl_profile = classify_url("https://www.artstation.com/wlop")
    assert cl_profile.platform == "artstation"
    assert cl_profile.kind == "profile"
    assert cl_profile.engine == "gallery-dl"

    cl_post = classify_url("https://www.artstation.com/artwork/abc123")
    assert cl_post.platform == "artstation"
    assert cl_post.kind == "post"

    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        plats = client.get("/api/platforms").json()["platforms"]
        assert any(p["platform"] == "artstation" for p in plats)


def test_models_catalog_and_optional_wfd(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        r = client.get("/api/models/catalog")
        assert r.status_code == 200
        data = r.json()
        cat_ids = {c["id"] for c in data["categories"]}
        assert {"classification", "tagging", "detection_bbox", "segmentation", "embeddings_ocr"}.issubset(cat_ids)

        env_ids = {e["id"] for e in data["environments"]}
        assert "pytorch" in env_ids
        assert "wfd_optional" in env_ids

        # Register a custom future model
        r_add = client.post("/api/models/catalog", json={
            "name": "Custom BBox Detector",
            "category": "detection_bbox",
            "runtime": "ultralytics",
            "source": "local/custom.pt",
            "local_path": "models/detection/custom.pt",
            "vram_gb": 1.2,
        })
        assert r_add.status_code == 200
        model_id = r_add.json()["model"]["id"]

        # Toggle model
        r_patch = client.patch(f"/api/models/catalog/{model_id}", json={"enabled": False})
        assert r_patch.status_code == 200
        assert r_patch.json()["model"]["enabled"] is False

        # Delete custom model
        r_del = client.delete(f"/api/models/catalog/{model_id}")
        assert r_del.status_code == 200

        # Configure optional WFDownloader path
        fake_wfd = tmp_path / "WFD.jar"
        fake_wfd.write_text("dummy", encoding="utf-8")
        r_opt = client.patch("/api/models/optional-tools", json={"wfd_path": str(fake_wfd)})
        assert r_opt.status_code == 200
        wfd_env = next(e for e in r_opt.json()["environments"] if e["id"] == "wfd_optional")
        assert wfd_env["installed"] is True


def test_external_providers_crud_and_masking(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        r_add = client.post("/api/providers", json={
            "name": "Local Ollama",
            "provider_type": "local_openai",
            "location": "local",
            "base_url": "http://127.0.0.1:19999/v1",
            "model_id": "qwen2.5vl:7b",
            "api_key": "sk-secret-test-key-1234",
            "capabilities": ["vision", "tagging"],
        })
        assert r_add.status_code == 200
        prov = r_add.json()["provider"]
        assert prov["has_api_key"] is True
        assert "api_key" not in prov
        assert "secret" not in prov["api_key_masked"]

        # List providers
        r_list = client.get("/api/providers")
        assert r_list.status_code == 200
        assert len(r_list.json()["providers"]) == 1

        # Test connection against unreachable local port -> returns clean failure report
        r_test = client.post(f"/api/providers/{prov['id']}/test")
        assert r_test.status_code == 200
        assert r_test.json()["test"]["ok"] is False

        # Delete
        r_del = client.delete(f"/api/providers/{prov['id']}")
        assert r_del.status_code == 200


def test_job_logs_are_in_english(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        # Pause platform so it doesn't actually download during offline test
        client.patch("/api/platforms/artstation", json={"paused": True})
        r = client.post("/api/jobs/collect", json={
            "name": "English Log Check",
            "urls": ["https://www.artstation.com/wlop"],
        })
        assert r.status_code == 200
        job = r.json()["job"]
        assert any("Job created with 1 target(s)." in lg["message"] for lg in job["logs"])
        r_pause = client.post(f"/api/jobs/{job['id']}/pause")
        assert any("Job paused by user." in lg["message"] for lg in r_pause.json()["job"]["logs"])


def test_prefly_status_and_quarantine_flow(tmp_path: Path):
    from PIL import Image

    ws = tmp_path / "ws"
    app = create_app(ws)
    with TestClient(app) as client:
        st = client.get("/api/prefly/status")
        assert st.status_code == 200
        body = st.json()
        assert len(body["available_models"]) == 2
        assert {m["id"] for m in body["available_models"]} == {"siglip384", "dinov2_large"}

        # Ingest one dummy image and simulate a Pre-Fly slop result
        stage = tmp_path / "stage"
        stage.mkdir()
        img_p = stage / "meme_test.jpg"
        Image.new("RGB", (64, 64), (120, 40, 200)).save(img_p)
        ctx = app.state.ctx
        ctx.ingestor.ingest_staging_dir(stage, platform="x", source_url="https://x.com/test", job_id="j1", item_id=1)

        assets = client.get("/api/assets").json()["items"]
        assert len(assets) == 1
        aid = assets[0]["id"]

        # Seed cached Pre-Fly result
        ctx.prefly._write_results_file({
            "models": ["siglip384", "dinov2_large"],
            "finished_at": "2026-11-29T00:00:00Z",
            "items": [{
                "asset_id": aid,
                "filename": Path(assets[0]["path"]).name,
                "path": assets[0]["path"],
                "platform": "x",
                "author": "test",
                "predicted_category": "memes_comics_shitpost",
                "is_slop": True,
                "agreement": "both_slop",
                "p_art": 0.02,
                "confidence": 0.91,
                "per_model": {},
            }],
        })

        res = client.get("/api/prefly/results?filter_mode=slop").json()
        assert res["total"] == 1
        assert res["items"][0]["predicted_category"] == "memes_comics_shitpost"

        # Quarantine selected slop -> moves to sandbox/prefly_by_category/memes_comics_shitpost/ and removes from active Library
        q = client.post("/api/prefly/quarantine", json={"asset_ids": [aid]})
        assert q.status_code == 200
        qbody = q.json()
        assert qbody["moved_count"] == 1
        dst = Path(qbody["moved"][0]["destination"])
        assert dst.exists()
        assert dst.parent.name == "memes_comics_shitpost"
        assert dst.parent.parent.name == "prefly_by_category"

        # Active library should now be empty
        assert client.get("/api/assets").json()["total"] == 0

        # Test hard-case rescue: mark-art keeps original in Library and copies to Realartworks
        stage2 = tmp_path / "stage2"
        stage2.mkdir()
        hard_p = stage2 / "hard_case_art.jpg"
        Image.new("RGB", (64, 64), (20, 180, 90)).save(hard_p)
        ctx.ingestor.ingest_staging_dir(stage2, platform="x", source_url="https://x.com/artist", job_id="j2", item_id=2)
        assets2 = client.get("/api/assets").json()["items"]
        assert len(assets2) == 1
        aid2 = assets2[0]["id"]
        orig_path2 = Path(assets2[0]["path"])

        ctx.prefly._write_results_file({
            "models": ["siglip384", "dinov2_large"],
            "finished_at": "2026-11-29T00:00:00Z",
            "items": [{
                "asset_id": aid2,
                "filename": orig_path2.name,
                "path": str(orig_path2),
                "platform": "x",
                "author": "artist",
                "predicted_category": "photos_people_irl",
                "is_slop": True,
                "agreement": "disagree",
                "p_art": 0.41,
                "confidence": 0.59,
                "per_model": {},
            }],
        })

        m_res = client.post("/api/prefly/mark-art", json={"asset_ids": [aid2]})
        assert m_res.status_code == 200
        mb = m_res.json()
        assert mb["copied_count"] == 1
        copy_path = Path(mb["copied"][0]["copy_path"])
        assert copy_path.exists()
        assert copy_path.parent.name == "Realartworks"
        # Original file MUST still exist and remain active in Library!
        assert orig_path2.exists()
        assert client.get("/api/assets").json()["total"] == 1
        # And removed from flagged slop list
        assert client.get("/api/prefly/results?filter_mode=slop").json()["total"] == 0

        # Undo last action (mark-art) -> deletes copy in Realartworks and restores to flagged slop list
        u1 = client.post("/api/prefly/undo")
        assert u1.status_code == 200
        assert u1.json()["ok"] is True
        assert not copy_path.exists()
        assert client.get("/api/prefly/results?filter_mode=slop").json()["total"] == 1

        # Undo previous action (quarantine of aid) -> moves file back from sandbox to Library
        u2 = client.post("/api/prefly/undo")
        assert u2.status_code == 200
        assert u2.json()["ok"] is True
        assert not dst.exists()
        assert client.get("/api/assets").json()["total"] == 2


def test_playwright_firefox_helpers_and_job_engine(tmp_path: Path):
    from curator.collect.playwright_runner import (
        parse_netscape_cookies_for_playwright,
        upgrade_media_url,
    )

    assert "name=orig" in upgrade_media_url("https://pbs.twimg.com/media/AbCdEf.jpg?format=jpg&name=small")
    assert "/img/feed_fullsize/" in upgrade_media_url("https://cdn.bsky.app/img/feed_thumbnail/plain/did:plc:123/abc@jpeg")
    assert "/large/" in upgrade_media_url("https://cdna.artstation.com/p/assets/images/001/smaller_square/img.jpg")

    cfile = tmp_path / "cookies.txt"
    cfile.write_text("#HttpOnly_.x.com\tTRUE\t/\tTRUE\t1893456000\tauth_token\tabc123\n", encoding="utf-8")
    cookies = parse_netscape_cookies_for_playwright(cfile)
    assert len(cookies) == 1
    assert cookies[0]["name"] == "auth_token"
    assert cookies[0]["httpOnly"] is True

    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        client.patch("/api/platforms/bluesky", json={"paused": True})
        r = client.post("/api/jobs/collect", json={
            "name": "PW Engine Test",
            "urls": ["https://bsky.app/profile/bsky.app"],
            "options": {"force_engine": "playwright-firefox"},
        })
        assert r.status_code == 200
        assert r.json()["job"]["items"][0]["engine"] == "playwright-firefox"


def test_scraper_updater_includes_playwright_and_firefox_sync(tmp_path: Path, monkeypatch):
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        # Even if legacy settings only listed gallery-dl & yt-dlp, playwright must appear
        client.patch("/api/settings", json={"tools": {"packages": ["gallery-dl", "yt-dlp"]}})
        tools_res = client.get("/api/tools").json()
        names = [t["name"] for t in tools_res["tools"]]
        assert names == ["gallery-dl", "yt-dlp", "playwright"]
        pw_entry = next(t for t in tools_res["tools"] if t["name"] == "playwright")
        assert "Firefox" in pw_entry["upstream"]

        # Test targeted single-package update for playwright (`?package=playwright`)
        ran_cmds: list[list[str]] = []

        def fake_run(cmd, *a, **kw):
            ran_cmds.append(list(cmd))
            m = MagicMock()
            m.returncode = 0
            m.stdout = "ok"
            m.stderr = ""
            return m

        with patch("curator.updater.subprocess.run", side_effect=fake_run):
            upd = client.post("/api/tools/update?channel=stable&package=playwright")
            assert upd.status_code == 200
            pw_after = next(t for t in upd.json()["tools"] if t["name"] == "playwright")
            assert pw_after["status"] == "ok"

        # Should have run ONLY playwright pip upgrade + `playwright install firefox` (not gallery-dl/yt-dlp)
        assert len(ran_cmds) == 2
        assert "playwright" in ran_cmds[0]
        assert ran_cmds[1][-3:] == ["playwright", "install", "firefox"]


