"""Unit tests for Telegram Web (`t.me`, `telegram.me`, `web.telegram.org`)
URL normalization, classification, job routing, and Playwright DOM post extraction.
"""
from __future__ import annotations

import io
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from curator.app import create_app
from curator.collect.classifier import classify_many, classify_url, normalize_url
from curator.collect.playwright_runner import _extract_telegram_posts_js, _run_telegram_tme_item


def test_telegram_url_normalization_and_classification():
    # Bare public channel upgrades to /s/<channel> web preview
    assert normalize_url("https://t.me/durov") == "https://t.me/s/durov"
    assert normalize_url("http://telegram.me/art_daily") == "https://t.me/s/art_daily"

    c_chan = classify_url("https://t.me/durov")
    assert c_chan.platform == "telegram"
    assert c_chan.kind == "profile"
    assert c_chan.identifier == "@durov"
    assert c_chan.engine == "playwright-firefox"
    assert c_chan.auth_hint == "optional"

    # Explicit /s/<channel>
    c_prev = classify_url("https://t.me/s/concept_vault")
    assert c_prev.platform == "telegram"
    assert c_prev.kind == "profile"
    assert c_prev.identifier == "@concept_vault"
    assert c_prev.engine == "playwright-firefox"

    # Single channel post (both /<chan>/<id> and /s/<chan>/<id>)
    c_post1 = classify_url("https://t.me/durov/342")
    assert c_post1.platform == "telegram"
    assert c_post1.kind == "post"
    assert c_post1.identifier == "@durov/342"
    assert c_post1.engine == "playwright-firefox"

    c_post2 = classify_url("https://t.me/s/durov/342")
    assert c_post2.platform == "telegram"
    assert c_post2.kind == "post"
    assert c_post2.identifier == "@durov/342"

    # Private invite links (+hash and /joinchat/) require auth and are NOT rewritten to /s/
    c_inv1 = classify_url("https://t.me/+AbCdEfGh123")
    assert c_inv1.platform == "telegram"
    assert c_inv1.kind == "collection"
    assert c_inv1.auth_hint == "required"
    assert "/s/" not in c_inv1.normalized_url

    c_inv2 = classify_url("https://t.me/joinchat/SecretRoom99")
    assert c_inv2.platform == "telegram"
    assert c_inv2.kind == "collection"
    assert c_inv2.auth_hint == "required"

    # web.telegram.org SPA preserves fragment chat handle
    c_spa = classify_url("https://web.telegram.org/k/#@art_archive")
    assert c_spa.platform == "telegram"
    assert c_spa.kind == "collection"
    assert c_spa.identifier == "@art_archive"
    assert c_spa.auth_hint == "required"
    assert c_spa.normalized_url.endswith("#@art_archive")

    batch = classify_many(["https://t.me/durov", "https://t.me/durov/10"])
    assert batch["by_platform"] == {"telegram": 2}


def test_telegram_platform_registered_and_auto_routed_to_playwright(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        plats = client.get("/api/platforms").json()["platforms"]
        tg = next((p for p in plats if p["platform"] == "telegram"), None)
        assert tg is not None
        assert tg["engine"] == "playwright-firefox"

        # Pause platform so job stays queued offline while verifying engine assignment
        client.patch("/api/platforms/telegram", json={"paused": True})
        res = client.post("/api/jobs/collect", json={
            "name": "Telegram Job Routing",
            "urls": ["https://t.me/art_channel", "https://t.me/art_channel/42"],
        })
        assert res.status_code == 200
        items = res.json()["job"]["items"]
        assert len(items) == 2
        assert all(it["platform"] == "telegram" for it in items)
        assert all(it["engine"] == "playwright-firefox" for it in items)
        assert items[0]["normalized_url"] == "https://t.me/s/art_channel"


def test_telegram_dom_extractor_in_headless_firefox():
    """Verify `_extract_telegram_posts_js()` parses photos, videos, captions, hashtags,
    timestamps, views, and post IDs from real `.tgme_widget_message` markup in Firefox.
    """
    from playwright.sync_api import sync_playwright

    sample_html = """<!doctype html>
    <html><body>
      <div class="tgme_channel_info_header_title">Concept Art Daily</div>
      <div class="tgme_widget_message" data-post="concept_daily/101">
        <div class="tgme_widget_message_owner_name">Concept Art Daily</div>
        <a class="tgme_widget_message_photo_wrap" style="width:800px;background-image:url('https://cdn4.telesco.pe/file/img_101_a.jpg')"></a>
        <a class="tgme_widget_message_photo_wrap" style="width:800px;background-image:url('https://cdn4.telesco.pe/file/img_101_b.jpg')"></a>
        <div class="tgme_widget_message_text">Environment study by Jane Doe<br><a href="?q=%23scifi">#scifi</a> <a href="?q=%23painting">#painting</a></div>
        <span class="tgme_widget_message_views">14.2K</span>
        <a class="tgme_widget_message_date"><time datetime="2026-11-30T15:30:00+00:00">15:30</time></a>
      </div>
      <div class="tgme_widget_message" data-post="concept_daily/102">
        <video class="tgme_widget_message_video" src="https://cdn4.telesco.pe/file/turntable_102.mp4"></video>
        <div class="tgme_widget_message_text">3D turntable timelapse</div>
        <a class="tgme_widget_message_date"><time datetime="2026-11-30T16:00:00+00:00">16:00</time></a>
      </div>
    </body></html>
    """

    with sync_playwright() as pw:
        try:
            browser = pw.firefox.launch(headless=True)
        except Exception as exc:
            if "CanCreateUserNamespace" in str(exc) or "Could not find profile folder" in str(exc):
                pytest.skip("Headless Firefox requires host user namespaces outside restricted sandbox")
            raise
        page = browser.new_page()
        page.goto("data:text/html;charset=utf-8," + quote(sample_html))
        out = page.evaluate(_extract_telegram_posts_js())
        browser.close()

    assert out["channel_title"] == "Concept Art Daily"
    assert out["count"] == 2
    p1, p2 = out["posts"]

    assert p1["channel"] == "concept_daily"
    assert p1["post_id"] == "101"
    assert p1["post_url"] == "https://t.me/concept_daily/101"
    assert "Environment study by Jane Doe" in p1["text"]
    assert p1["hashtags"] == ["scifi", "painting"]
    assert p1["date"] == "2026-11-30T15:30:00+00:00"
    assert p1["views"] == "14.2K"
    assert [m["url"] for m in p1["media"]] == [
        "https://cdn4.telesco.pe/file/img_101_a.jpg",
        "https://cdn4.telesco.pe/file/img_101_b.jpg",
    ]

    assert p2["post_id"] == "102"
    assert p2["media"] == [{"url": "https://cdn4.telesco.pe/file/turntable_102.mp4", "kind": "video"}]


def test_run_telegram_tme_item_pagination_sidecars_and_optimizer(tmp_path: Path):
    """End-to-end unit test of `_run_telegram_tme_item`:
    verifies `?before=` backward pagination, sidecar JSON provenance into SQLite,
    archive deduplication, and optional image optimization during Telegram ingest.
    """
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    ctx = app.state.ctx

    buf1 = io.BytesIO()
    Image.new("RGBA", (2200, 1400), (80, 120, 220, 255)).save(buf1, format="PNG")
    img_bytes_1 = buf1.getvalue()

    buf2 = io.BytesIO()
    Image.new("RGB", (1000, 1000), (220, 120, 80)).save(buf2, format="JPEG")
    img_bytes_2 = buf2.getvalue()

    visited_urls: list[str] = []

    fake_page = MagicMock()
    fake_page.url = "https://t.me/s/concept_daily"

    def fake_goto(u: str, **kwargs):
        visited_urls.append(u)
        resp = MagicMock()
        resp.status = 200
        return resp

    fake_page.goto.side_effect = fake_goto
    # Page 1 returns post 50; Page 2 (?before=50) returns post 49
    fake_page.evaluate.side_effect = [
        {
            "channel_title": "Concept Daily",
            "count": 1,
            "posts": [{
                "data_post": "concept_daily/50",
                "channel": "concept_daily",
                "post_id": "50",
                "author": "Concept Daily",
                "channel_title": "Concept Daily",
                "text": "Post 50 caption #env",
                "date": "2026-12-01T10:00:00+00:00",
                "views": "5K",
                "hashtags": ["env"],
                "post_url": "https://t.me/concept_daily/50",
                "media": [{"url": "https://cdn4.telesco.pe/file/p50.png", "kind": "photo"}],
            }],
        },
        {
            "channel_title": "Concept Daily",
            "count": 1,
            "posts": [{
                "data_post": "concept_daily/49",
                "channel": "concept_daily",
                "post_id": "49",
                "author": "Concept Daily",
                "channel_title": "Concept Daily",
                "text": "Older post 49 #sketch",
                "date": "2026-11-30T10:00:00+00:00",
                "views": "4K",
                "hashtags": ["sketch"],
                "post_url": "https://t.me/concept_daily/49",
                "media": [{"url": "https://cdn4.telesco.pe/file/p49.jpg", "kind": "photo"}],
            }],
        },
    ]

    fake_ctx = MagicMock()
    fake_ctx.new_page.return_value = fake_page
    fake_browser = MagicMock()
    fake_browser.new_context.return_value = fake_ctx
    fake_pw = MagicMock()
    fake_pw.firefox.launch.return_value = fake_browser
    fake_pw_cm = MagicMock()
    fake_pw_cm.__enter__.return_value = fake_pw

    class FakeHttpClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url: str):
            r = MagicMock()
            r.status_code = 200
            if "p50" in url:
                r.content = img_bytes_1
                r.headers = {"content-type": "image/png"}
            else:
                r.content = img_bytes_2
                r.headers = {"content-type": "image/jpeg"}
            return r

    staging = ctx.ws.job_dir("sandbox", "job_tg") / "item_1"
    staging.mkdir(parents=True, exist_ok=True)
    log_file = ctx.ws.job_dir("captures", "job_tg") / "item_1.log"
    archive_path = ctx.ws.p("archives", "playwright_firefox_telegram.txt")
    logs: list[tuple[str, str]] = []

    with patch("playwright.sync_api.sync_playwright", return_value=fake_pw_cm), \
         patch("curator.collect.playwright_runner.httpx.Client", FakeHttpClient):
        res = _run_telegram_tme_item(
            ws=ctx.ws,
            ingestor=ctx.ingestor,
            job_id="job_tg",
            item={"id": 1, "platform": "telegram", "normalized_url": "https://t.me/s/concept_daily"},
            options={
                "image_optimization": {
                    "enabled": True,
                    "only_above_px": 2000,
                    "max_dimension_px": 1400,
                    "format": "webp",
                }
            },
            sleep_req=[0.0, 0.0],
            user_agent="TestUA",
            pw_cookies=[],
            staging_dir=staging,
            log_file=log_file,
            use_archive=True,
            archive_path=archive_path,
            archived=set(),
            max_items=2,
            cancel_event=threading.Event(),
            log_cb=lambda lvl, msg: logs.append((lvl, msg)),
        )

    assert res.ok is True
    assert res.downloaded == 2
    assert visited_urls == [
        "https://t.me/s/concept_daily",
        "https://t.me/s/concept_daily?before=50",
    ]
    assert any("optimized 1" in msg for _, msg in logs)

    with TestClient(app) as client:
        assets = client.get("/api/assets").json()["items"]
        assert len(assets) == 2
        origins = [client.get(f"/api/assets/{a['id']}").json()["origins"][0] for a in assets]
        post_ids = {o["post_id"] for o in origins}
        assert post_ids == {"50", "49"}
        p50_origin = next(o for o in origins if o["post_id"] == "50")
        assert "Post 50 caption" in p50_origin["text"]
        assert "env" in p50_origin["tags"]

