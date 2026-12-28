from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from curator.app import create_app


def _make_img(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path, format="PNG")


def test_seen_assets_blocks_redownload_after_permanent_delete(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        ctx = app.state.ctx
        st = ctx.ws.p("sandbox", "st1")
        _make_img(st / "art1.png", (10, 20, 30))
        (st / "art1.png.json").write_text(
            json.dumps({"author": "ArtistA", "post_id": "p_1001", "post_url": "https://x.com/ArtistA/status/1001"}),
            encoding="utf-8",
        )
        res = ctx.ingestor.ingest_staging_dir(st, platform="x", source_url="https://x.com/ArtistA")
        assert res["new_assets"] == 1
        assert ctx.ingestor.is_source_seen("x", post_id="p_1001") is True

        asset = ctx.db.one("SELECT id FROM assets")
        assert asset is not None
        del_res = client.post("/api/assets/delete", json={"asset_ids": [asset["id"]], "permanent": True})
        assert del_res.status_code == 200
        assert del_res.json()["deleted_count"] == 1
        assert ctx.db.one("SELECT COUNT(*) AS n FROM assets")["n"] == 0
        # Provenance ledger still remembers it as deleted
        assert ctx.ingestor.is_source_seen("x", post_id="p_1001") is True

        # Re-crawling the exact same image must NOT re-ingest it
        st2 = ctx.ws.p("sandbox", "st2")
        _make_img(st2 / "art1_again.png", (10, 20, 30))
        res2 = ctx.ingestor.ingest_staging_dir(st2, platform="x", source_url="https://x.com/ArtistA")
        assert res2["new_assets"] == 0
        assert res2["duplicate_assets"] == 1
        assert ctx.db.one("SELECT COUNT(*) AS n FROM assets")["n"] == 0


def test_random_split_8_subsets_preserves_artist_and_prevents_redownload(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        ctx = app.state.ctx
        st = ctx.ws.p("sandbox", "st_lucky")
        for i in range(16):
            _make_img(st / f"img_{i:02d}.png", (i * 15, 40, 80))
            (st / f"img_{i:02d}.txt").write_text(f"tag_{i}", encoding="utf-8")
            (st / f"img_{i:02d}.png.json").write_text(json.dumps({"author": "Luckyonn"}), encoding="utf-8")

        ctx.ingestor.ingest_staging_dir(st, platform="pawchive", source_url="https://pawchive.pw/u/Luckyonn")

        resp = client.post(
            "/api/subsets/random-split",
            json={"name_prefix": "Luckyonn", "n_splits": 8, "seed": 42, "author": "Luckyonn", "move_to_subfolders": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_assets"] == 16
        assert body["n_splits"] == 8
        assert all(s["count"] == 2 for s in body["subsets"])

        # Physical subfolders exist with .png + .txt inside Luckyonn/
        lucky_dir = ctx.ws.library / "raw" / "pawchive" / "Luckyonn"
        for idx in range(1, 9):
            sub = lucky_dir / f"subset_{idx:02d}"
            assert sub.is_dir()
            assert len(list(sub.glob("*.png"))) == 2
            assert len(list(sub.glob("*.txt"))) == 2

        # UI / API still sees Luckyonn as ONE single artist with 16 assets
        lib = client.get("/api/assets").json()
        assert lib["total"] == 16
        assert len(lib["top_authors"]) == 1
        assert lib["top_authors"][0]["author"] == "Luckyonn"
        assert lib["top_authors"][0]["count"] == 16

        # Re-crawling one of the moved images does NOT duplicate it
        st2 = ctx.ws.p("sandbox", "st_recrawl")
        _make_img(st2 / "img_00.png", (0, 40, 80))
        res2 = ctx.ingestor.ingest_staging_dir(st2, platform="pawchive", source_url="https://pawchive.pw/u/Luckyonn")
        assert res2["new_assets"] == 0
        assert res2["duplicate_assets"] == 1


def test_artist_alias_tree_suggestions_and_virtual_grouping(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        ctx = app.state.ctx
        st = ctx.ws.p("sandbox", "st_alias")
        _make_img(st / "a1.png", (100, 10, 10))
        (st / "a1.png.json").write_text(json.dumps({"author": "Luckyonn"}), encoding="utf-8")
        _make_img(st / "a2.png", (10, 100, 10))
        (st / "a2.png.json").write_text(json.dumps({"author": "luckyonn_alt"}), encoding="utf-8")

        ctx.ingestor.ingest_staging_dir(st, platform="x", source_url="https://x.com/Luckyonn")

        # Auto-detection should suggest merging Luckyonn + luckyonn_alt
        sugs = client.get("/api/aliases/suggestions").json()["suggestions"]
        assert len(sugs) >= 1
        assert any({"Luckyonn", "luckyonn_alt"} <= {m["raw_author"] for m in s["members"]} for s in sugs)

        # Create virtual tree
        up = client.post(
            "/api/aliases",
            json={
                "canonical_name": "Luckyonn",
                "aliases": [
                    {"platform": "x", "raw_author": "Luckyonn"},
                    {"platform": "x", "raw_author": "luckyonn_alt"},
                ],
            },
        )
        assert up.status_code == 200
        assert up.json()["entity"]["asset_count"] == 2

        # Library groups both accounts into one virtual artist & expands filter
        lib = client.get("/api/assets?author=Luckyonn").json()
        assert lib["total"] == 2
        assert len(lib["top_authors"]) == 1
        assert lib["top_authors"][0]["author"] == "Luckyonn"
        assert lib["top_authors"][0]["alias_count"] == 2
