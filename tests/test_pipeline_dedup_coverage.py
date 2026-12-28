from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from curator.app import create_app
from curator.classifier_axes import map_axes
from curator.dedup import find_duplicates_3level


def _draw_pattern(path: Path, variant: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (128, 128), (240, 240, 240))
    d = ImageDraw.Draw(im)
    if variant == "circle":
        d.ellipse((20, 20, 108, 108), fill=(200, 40, 40), outline=(0, 0, 0), width=3)
    elif variant == "circle_recomp":
        d.ellipse((20, 20, 108, 108), fill=(198, 42, 42), outline=(0, 0, 0), width=3)
    elif variant == "stripes":
        for x in range(0, 128, 16):
            d.rectangle((x, 0, x + 8, 128), fill=(20, 60, 180))
    im.save(path, format="PNG")


def test_3level_dedup_distinguishes_duplicate_from_similar_distinct(tmp_path: Path):
    p1 = tmp_path / "c1.png"
    p2 = tmp_path / "c2.png"
    p3 = tmp_path / "s3.png"
    _draw_pattern(p1, "circle")
    _draw_pattern(p2, "circle_recomp")
    _draw_pattern(p3, "stripes")

    # Give p1 and p3 artificially close embeddings (0.98) to simulate same character/pose,
    # while their actual pixel structure (SSIM) is completely different.
    emb = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.98, 0.19, 0.0],
    ], dtype=np.float32)

    res = find_duplicates_3level(
        [
            {"id": 1, "path": str(p1)},
            {"id": 2, "path": str(p2)},
            {"id": 3, "path": str(p3)},
        ],
        embeddings=emb,
        phash_max_dist=6,
        embed_min_sim=0.90,
        ssim_confirm_threshold=0.85,
    )
    assert any({d["asset_a"], d["asset_b"]} == {1, 2} for d in res["confirmed_duplicates"])
    assert any({d["asset_a"], d["asset_b"]} == {1, 3} for d in res["similar_distinct"])
    assert not any({d["asset_a"], d["asset_b"]} == {1, 3} for d in res["confirmed_duplicates"])


def test_two_axis_classification_profiles():
    a = map_axes("photos_people_irl", confidence=0.92, profile="illustration_2d")
    assert a["visual_category"] == "Fotografia"
    assert a["dataset_relevance"] == "Não relevante"

    b = map_axes("photos_people_irl", confidence=0.92, profile="photography_irl")
    assert b["visual_category"] == "Fotografia"
    assert b["dataset_relevance"] == "Relevante"

    c = map_axes("Realartworks", confidence=0.40, profile="illustration_2d", uncertain_below=0.55)
    assert c["visual_category"] == "Ilustração"
    assert c["dataset_relevance"] == "Incerto"


def test_pipeline_runs_and_coverage_analytics(tmp_path: Path):
    app = create_app(tmp_path / "ws")
    with TestClient(app) as client:
        ctx = app.state.ctx
        st = ctx.ws.p("sandbox", "st_pl")
        _draw_pattern(st / "img1.png", "circle")
        (st / "img1.txt").write_text("1girl, solo", encoding="utf-8")
        (st / "img1.png.json").write_text(json.dumps({"author": "ArtistPl"}), encoding="utf-8")
        _draw_pattern(st / "img2.png", "stripes")
        (st / "img2.png.json").write_text(json.dumps({"author": "ArtistPl"}), encoding="utf-8")
        ctx.ingestor.ingest_staging_dir(st, platform="x", source_url="https://x.com/ArtistPl")

        # Mark asset 1 as watermark-cleaned & asset 2 as needs_review
        assets = ctx.db.query("SELECT id FROM assets ORDER BY id ASC")
        aid1, aid2 = int(assets[0]["id"]), int(assets[1]["id"])
        ctx.pipeline._set_stage(aid1, "watermark", "done")
        ctx.pipeline._set_stage(aid2, "watermark", "needs_review")

        cov = client.get("/api/analytics/coverage").json()
        assert cov["summary"]["total"] == 2
        assert cov["summary"]["watermark_edited"] == 1
        assert cov["summary"]["watermark_edited_pct"] == 50.0
        assert cov["summary"]["tagged"] == 1
        assert cov["summary"]["needs_review"] == 1

        # Approve review item
        app_res = client.post("/api/pipeline/review/approve", json={"asset_ids": [aid2], "stage_id": "watermark"})
        assert app_res.status_code == 200
        assert app_res.json()["approved"] == 1

        # Run configurable pipeline (dedup + classify + tagger, watermark disabled for fast unit test)
        presets = client.get("/api/pipeline/presets").json()
        assert "cost_optimal" in presets["presets"]
        assert "high_recall" in presets["presets"]

        stages = presets["presets"]["cost_optimal"]["stages"]
        for s in stages:
            if s["id"] == "watermark":
                s["enabled"] = False

        run_res = client.post("/api/pipeline/run", json={
            "preset": "cost_optimal",
            "dataset_profile": "illustration_2d",
            "stages": stages,
            "filters": {"author": "ArtistPl", "limit": 10},
        })
        assert run_res.status_code == 200
        run_id = run_res.json()["id"]

        for _ in range(30):
            r = client.get(f"/api/pipeline/runs/{run_id}").json()
            if r["status"] in ("completed", "error"):
                break
            time.sleep(0.1)
        assert r["status"] == "completed"
        assert r["total"] == 2
