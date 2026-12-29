"""Unit tests for library query scalability, SQLite index usage, and thumbnail caching."""
from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"
os.environ.setdefault("CURATOR_WORKSPACE", "/tmp/curator_pytest_bootstrap_ws")

from curator.app import create_app


def _seed_large_library(app_ctx, count: int = 5000) -> None:
    now = "2026-12-28T00:00:00Z"
    platforms = ("x", "pixiv", "danbooru")
    assets_rows = []
    origins_rows = []
    for i in range(1, count + 1):
        sha = f"{i:064x}"
        w = 200 if i % 10 == 0 else 1024
        h = 200 if i % 10 == 0 else 1024
        fpath = f"/tmp/fake_{i}.webp"
        assets_rows.append((sha, fpath, "image", "webp", 12345, w, h, "active", now))
        plat = platforms[i % len(platforms)]
        author = f"artist_{i % 50}"
        origins_rows.append((i, plat, author, f"post_{i}", f"https://example.com/{i}", "tag1 tag2", "caption", fpath, now))

    with app_ctx.db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO assets(sha256, path, media_type, ext, size_bytes, width, height, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            assets_rows,
        )
        conn.executemany(
            """
            INSERT INTO asset_origins(asset_id, platform, author, post_id, post_url, tags, text, file_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            origins_rows,
        )


def test_sqlite_indexes_used_for_library_queries(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx
    _seed_large_library(ctx, count=1000)

    with ctx.db.connect() as conn:
        plan_assets = " ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM assets a WHERE a.status='active' ORDER BY a.id DESC LIMIT 60 OFFSET 300"
            ).fetchall()
        )
        plan_origins = " ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM asset_origins ao WHERE ao.asset_id=42"
            ).fetchall()
        )

    assert "ix_assets_status_id" in plan_assets
    assert "ix_origins_asset_id" in plan_origins


def test_library_pagination_and_filtering_stay_fast_at_scale(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx
    _seed_large_library(ctx, count=5000)
    client = TestClient(app)

    t0 = time.perf_counter()
    r1 = client.get("/api/assets?limit=60&offset=0")
    dt1 = time.perf_counter() - t0
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["total"] == 5000
    assert d1["low_res_count"] == 500
    assert len(d1["items"]) == 60
    assert len(d1["top_authors"]) == 50
    assert dt1 < 0.5, f"First page /api/assets took {dt1:.3f}s"

    # Deep offset + warm top_authors cache should be even faster
    t1 = time.perf_counter()
    r2 = client.get("/api/assets?limit=60&offset=2400")
    dt2 = time.perf_counter() - t1
    assert r2.status_code == 200
    assert len(r2.json()["items"]) == 60
    assert dt2 < 0.35, f"Deep offset /api/assets took {dt2:.3f}s"

    # Skipping authors on scroll pagination
    r3 = client.get("/api/assets?limit=60&offset=60&include_authors=false")
    assert r3.status_code == 200
    assert r3.json()["top_authors"] == []

    # Filtered query + dashboard
    t2 = time.perf_counter()
    r4 = client.get("/api/assets?platform=pixiv&res_mode=below&limit=60")
    r5 = client.get("/api/dashboard")
    dt3 = time.perf_counter() - t2
    assert r4.status_code == 200
    assert r5.status_code == 200
    assert r5.json()["counts"]["total_assets"] == 5000
    assert dt3 < 2.0, f"Filtered /api/assets + /api/dashboard took {dt3:.3f}s"


def test_thumbnail_response_sets_cache_control(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws")
    ctx = app.state.ctx
    sha = "a" * 64
    tpath = ctx.ingestor.thumb_path(sha)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(tpath, format="WEBP")

    with ctx.db.connect() as conn:
        conn.execute(
            """
            INSERT INTO assets(sha256, path, media_type, ext, size_bytes, width, height, status, created_at)
            VALUES (?, ?, 'image', 'webp', 123, 32, 32, 'active', '2026-12-28T00:00:00Z')
            """,
            (sha, str(tpath)),
        )

    client = TestClient(app)
    resp = client.get("/api/assets/1/thumb")
    assert resp.status_code == 200
    assert "max-age=86400" in resp.headers.get("cache-control", "")
