"""Unit tests for pager-aware Pawchive crawling (both gallery-dl & Playwright Firefox)
and real-time `progress_cb` / live log streaming while jobs are running.
"""
from __future__ import annotations

import io
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from curator.app import create_app
from curator.collect.gallery_dl_runner import run_gallery_dl_item
from curator.collect.playwright_runner import _pawchive_next_offset_url, _run_pawchive_playwright_item


def test_pawchive_offset_helper_preserves_query():
    u1 = _pawchive_next_offset_url("https://pawchive.pw/patreon/user/102045978?q=", step=50)
    assert "o=50" in u1
    assert "q=" in u1
    u2 = _pawchive_next_offset_url("https://pawchive.pw/patreon/user/102045978?o=400&q=art", step=50)
    assert "o=450" in u2
    assert "q=art" in u2


def test_pawchive_playwright_pager_walks_multiple_pages_and_reports_live_progress(tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    ctx = app.state.ctx

    buf1, buf2 = io.BytesIO(), io.BytesIO()
    Image.effect_noise((400, 400), 60.0).convert("RGB").save(buf1, format="PNG")
    Image.effect_noise((400, 400), 90.0).convert("RGB").save(buf2, format="PNG")
    img_bytes_1, img_bytes_2 = buf1.getvalue(), buf2.getvalue()

    visited: list[str] = []
    fake_page = MagicMock()
    fake_page.url = "https://pawchive.pw/patreon/user/102045978?q="

    def fake_goto(u: str, **kwargs):
        visited.append(u)
        r = MagicMock()
        r.status = 200
        return r

    fake_page.goto.side_effect = fake_goto
    # Page 1: 1 post + DOM next link -> Page 2 (?o=50): 1 post + no next link
    fake_page.evaluate.side_effect = [
        ["/patreon/user/102045978/post/9001"],
        "https://pawchive.pw/patreon/user/102045978?o=50&q=",
        ["/patreon/user/102045978/post/9002"],
        "",
    ]

    fake_ctx = MagicMock()
    fake_ctx.new_page.return_value = fake_page
    fake_browser = MagicMock()
    fake_browser.new_context.return_value = fake_ctx
    fake_pw = MagicMock()
    fake_pw.firefox.launch.return_value = fake_browser
    fake_pw_cm = MagicMock()
    fake_pw_cm.__enter__.return_value = fake_pw

    class FakeHttp:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url: str, **kw):
            r = MagicMock()
            r.status_code = 200
            if "/api/v1/" in url:
                pid = url.rsplit("/", 1)[-1]
                r.json.return_value = {
                    "id": pid,
                    "title": f"Post {pid}",
                    "content": f"Artwork {pid}",
                    "tags": ["art"],
                    "published": "2026-12-01T00:00:00Z",
                    "file": {"path": f"/ab/cd/{pid}.png", "name": f"{pid}.png"},
                    "attachments": [],
                }
            else:
                r.content = img_bytes_1 if "9001" in url else img_bytes_2
                r.headers = {"content-type": "image/png"}
            return r

    staging = ctx.ws.job_dir("sandbox", "j_pw") / "item_1"
    staging.mkdir(parents=True, exist_ok=True)
    log_file = ctx.ws.job_dir("captures", "j_pw") / "item_1.log"
    archive_path = ctx.ws.p("archives", "playwright_firefox_pawchive.txt")

    logs: list[str] = []
    progress_ticks: list[tuple[int, int]] = []

    with patch("playwright.sync_api.sync_playwright", return_value=fake_pw_cm), \
         patch("curator.collect.playwright_runner.httpx.Client", FakeHttp):
        res = _run_pawchive_playwright_item(
            ws=ctx.ws,
            ingestor=ctx.ingestor,
            job_id="j_pw",
            item={"id": 1, "platform": "pawchive", "normalized_url": "https://pawchive.pw/patreon/user/102045978?q="},
            options={},
            sleep_req=[0.0, 0.0],
            user_agent="TestUA",
            pw_cookies=[],
            staging_dir=staging,
            log_file=log_file,
            use_archive=True,
            archive_path=archive_path,
            archived=set(),
            max_items=0,  # unlimited -> must crawl both pages!
            cancel_event=threading.Event(),
            log_cb=lambda lvl, msg: logs.append(msg),
            progress_cb=lambda dl, sk: progress_ticks.append((dl, sk)),
        )

    assert res.ok is True
    assert res.downloaded == 2
    assert visited == [
        "https://pawchive.pw/patreon/user/102045978?q=",
        "https://pawchive.pw/patreon/user/102045978?o=50&q=",
    ]
    assert sum(dl for dl, _ in progress_ticks) == 2
    assert any("Page 2:" in m for m in logs)


def test_gallery_dl_runner_streams_live_progress_and_logs_max_items_cap(tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    ctx = app.state.ctx

    staging = ctx.ws.job_dir("sandbox", "j_gdl") / "item_1"
    staging.mkdir(parents=True, exist_ok=True)
    f1 = staging / "img1.png"
    f2 = staging / "img2.png"
    Image.new("RGB", (100, 100), (10, 20, 30)).save(f1)
    Image.new("RGB", (100, 100), (40, 50, 60)).save(f2)

    class FakeProc:
        def __init__(self):
            self.stdout = iter([f"{f1}\n", f"{f2}\n", "# skipped_archived\n"])
            self.returncode = 0

        def poll(self):
            return 0

    logs: list[str] = []
    progress_ticks: list[tuple[int, int]] = []

    with patch("curator.collect.gallery_dl_runner.subprocess.Popen", return_value=FakeProc()):
        res = run_gallery_dl_item(
            ws=ctx.ws,
            settings=ctx.settings,
            ingestor=ctx.ingestor,
            job_id="j_gdl",
            item={
                "id": 1,
                "platform": "pawchive",
                "kind": "profile",
                "identifier": "patreon/102045978",
                "normalized_url": "https://pawchive.pw/patreon/user/102045978?q=",
            },
            platform_cfg=ctx.platforms.get("pawchive"),
            credential=None,
            options={"max_items": 3},
            cancel_event=threading.Event(),
            log_cb=lambda lvl, msg: logs.append(msg),
            progress_cb=lambda dl, sk: progress_ticks.append((dl, sk)),
        )

    assert res.ok is True
    assert res.downloaded == 2
    assert res.skipped == 1
    assert sum(dl for dl, _ in progress_ticks) == 2
    assert sum(sk for _, sk in progress_ticks) == 1
    assert any("Pager-aware API crawl" in m for m in logs)
    assert any("stopped at max_items=3" in m for m in logs)
