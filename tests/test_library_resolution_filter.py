"""Unit tests for Library minimum resolution filter (default 256px, customizable),
subset creation with resolution filters, selected & bulk `< N px` deletion,
platform-scoped deletion, and recoverable trash Undo vs. permanent disk deletion.
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from curator.app import create_app


def _seed_mixed_resolution_library(app, tmp_path: Path) -> None:
    # Platform 'x':
    #   - 600x200 (height < 256 -> low-res)
    #   - 180x500 (width < 256 -> low-res)
    #   - 255x256 (width == 255 < 256 -> boundary low-res)
    #   - 256x256 (both == 256 -> boundary OK!)
    #   - 1024x768 (high-res OK!) + .txt sidecar
    #   - video clip.mp4 (width=None -> non-image, never treated as low-res image)
    stage_x = tmp_path / "stage_x"
    stage_x.mkdir()
    Image.new("RGB", (600, 200), (200, 40, 40)).save(stage_x / "banner_thin.jpg")
    Image.new("RGB", (180, 500), (40, 200, 40)).save(stage_x / "strip_narrow.jpg")
    Image.new("RGB", (255, 256), (200, 200, 40)).save(stage_x / "edge_255.jpg")
    Image.new("RGB", (256, 256), (40, 200, 200)).save(stage_x / "edge_256_ok.jpg")
    hi = stage_x / "painting_hd.jpg"
    Image.new("RGB", (1024, 768), (40, 80, 220)).save(hi)
    hi.with_suffix(".txt").write_text("masterpiece, landscape", encoding="utf-8")
    (stage_x / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42_dummy_video_payload")

    app.state.ctx.ingestor.ingest_staging_dir(
        stage_x, platform="x", source_url="https://x.com/artist_a", fallback_author="artist_a"
    )

    # Platform 'telegram':
    #   - 120x120 sticker/avatar (low-res)
    stage_tg = tmp_path / "stage_tg"
    stage_tg.mkdir()
    Image.new("RGB", (120, 120), (150, 50, 150)).save(stage_tg / "tg_thumb.jpg")
    app.state.ctx.ingestor.ingest_staging_dir(
        stage_tg, platform="telegram", source_url="https://t.me/s/chan_b", fallback_author="chan_b"
    )


def test_default_256px_boundary_and_non_image_handling(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        _seed_mixed_resolution_library(app, tmp_path)

        # Default GET /api/assets uses res_threshold=256, res_mode='all'
        r_all = client.get("/api/assets").json()
        assert r_all["res_threshold"] == 256
        assert r_all["res_mode"] == "all"
        assert r_all["total"] == 7  # 6 images + 1 mp4
        # Low-res (<256 on width OR height): 600x200, 180x500, 255x256, 120x120 = 4 images
        assert r_all["low_res_count"] == 4

        # 'below': returns ONLY the 4 images with width < 256 or height < 256 (excludes 256x256, 1024x768, and mp4)
        r_below = client.get("/api/assets?res_mode=below").json()
        assert r_below["total"] == 4
        sizes_below = {(it["width"], it["height"]) for it in r_below["items"]}
        assert sizes_below == {(600, 200), (180, 500), (255, 256), (120, 120)}

        # 'above': hides the 4 low-res images, keeping 256x256, 1024x768, and clip.mp4 (3 items)
        r_above = client.get("/api/assets?res_mode=above").json()
        assert r_above["total"] == 3
        media_types = {it["media_type"] for it in r_above["items"]}
        assert media_types == {"image", "video"}


def test_custom_user_resolution_threshold_and_subset_creation(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        _seed_mixed_resolution_library(app, tmp_path)

        # User lowers threshold to 150px -> only 120x120 matches
        r_150 = client.get("/api/assets?res_threshold=150&res_mode=below").json()
        assert r_150["low_res_count"] == 1
        assert r_150["total"] == 1
        assert (r_150["items"][0]["width"], r_150["items"][0]["height"]) == (120, 120)

        # User raises threshold to 800px -> even 1024x768 has height 768 < 800, so all 6 images match!
        r_800 = client.get("/api/assets?res_threshold=800&res_mode=below").json()
        assert r_800["low_res_count"] == 6
        assert r_800["total"] == 6

        # Create a Subset from filtered view (res_mode='above', res_threshold=256, platform='x')
        sub_res = client.post("/api/subsets", json={
            "name": "Clean X Above 256",
            "asset_ids": [],
            "filters": {"platform": "x", "res_mode": "above", "res_threshold": 256},
        })
        assert sub_res.status_code == 200
        # On platform 'x', items not below 256px: 256x256, 1024x768, clip.mp4 = 3 items
        assert sub_res.json()["subset"]["count"] == 3


def test_delete_selected_with_sidecar_undo_and_scoped_permanent_delete(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        _seed_mixed_resolution_library(app, tmp_path)

        # Validation: empty delete request returns HTTP 400
        bad = client.post("/api/assets/delete", json={})
        assert bad.status_code == 400

        # 1) Delete specific selected asset (1024x768 with .txt sidecar) in recoverable mode -> Undo restores both!
        all_items = client.get("/api/assets").json()["items"]
        hd_item = next(it for it in all_items if it["width"] == 1024)
        hd_path = Path(hd_item["path"])
        hd_txt = hd_path.with_suffix(".txt")
        assert hd_path.exists() and hd_txt.exists()

        d_sel = client.post("/api/assets/delete", json={
            "asset_ids": [hd_item["id"]],
            "permanent": False,
        }).json()
        assert d_sel["deleted_count"] == 1
        assert d_sel["can_undo"] is True
        assert not hd_path.exists()
        assert not hd_txt.exists()
        assert client.get("/api/assets").json()["total"] == 6

        u_sel = client.post("/api/assets/undo").json()
        assert u_sel["ok"] is True
        assert u_sel["restored_count"] == 1
        assert hd_path.exists() and hd_txt.exists()
        assert client.get("/api/assets").json()["total"] == 7

        # 2) Platform-scoped bulk delete: delete < 256px ONLY on platform='telegram'
        d_tg = client.post("/api/assets/delete", json={
            "below_px": 256,
            "platform": "telegram",
            "permanent": True,
        }).json()
        assert d_tg["deleted_count"] == 1
        rem = client.get("/api/assets?res_threshold=256&res_mode=all").json()
        assert rem["total"] == 6
        assert rem["low_res_count"] == 3  # 3 low-res on 'x' remain untouched!

        # 3) Bulk delete remaining < 256px across all platforms permanently
        d_rest = client.post("/api/assets/delete", json={
            "below_px": 256,
            "permanent": True,
        }).json()
        assert d_rest["deleted_count"] == 3
        final = client.get("/api/assets?res_threshold=256&res_mode=all").json()
        assert final["total"] == 3
        assert final["low_res_count"] == 0
