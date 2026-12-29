"""Tests for Multimodal 4-Axis Architecture:
  - Phase 1: Anti-leakage Union-Find clustering & stratified Calibration/Blind Hold-out splits
  - Phase 2: SIFT/ORB + RANSAC local sub-image matching & non-destructive Smart Crop proposals
  - Phase 3: Conditional DAG 4-axis classification with Temperature Scaling & abstention
  - Phase 4: Copy-on-Write `asset_versions` lineage, selective invalidation, rollback & review queue
  - Uniform REST + CuratorAI MCP exposure
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from curator.app import create_app
from curator.dedup import compute_local_feature_match
from curator.mcp_server import build_mcp_server


def _make_framed_screenshot(path: Path) -> Path:
    """Create a synthetic 900x1200 mobile UI screenshot wrapping a colorful central artwork."""
    canvas = np.full((1200, 900, 3), 248, dtype=np.uint8)
    # Dark top and bottom uniform UI bars (triggers ui_chrome detector cleanly)
    canvas[:180, :] = (20, 22, 28)
    canvas[1020:, :] = (20, 22, 28)
    # Rich textured illustration in the center (840x840)
    rng = np.random.default_rng(7)
    art = np.zeros((840, 840, 3), dtype=np.uint8)
    for _ in range(120):
        cx, cy = int(rng.integers(40, 800)), int(rng.integers(40, 800))
        rad = int(rng.integers(18, 95))
        color = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.circle(art, (cx, cy), rad, color, -1)
    cv2.putText(art, "ART", (280, 440), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 255, 255), 8)
    canvas[180:1020, 30:870] = art
    cv2.imwrite(str(path), canvas)
    return path


def test_eval_clusters_zero_leakage_and_human_labeling(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "ws"
    sandbox = ws / "sandbox" / "prefly_by_category"
    (sandbox / "Realartworks").mkdir(parents=True)
    (sandbox / "screenshots_ui").mkdir(parents=True)

    # Create 6 visually distinct base images + 1 exact copy + 1 same-post_id sibling
    report_items = []
    for i in range(6):
        rng = np.random.default_rng(1000 + i * 97)
        arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        arr = cv2.resize(arr, (512, 512), interpolation=cv2.INTER_NEAREST)
        im = Image.fromarray(arr)
        folder = "Realartworks" if i < 3 else "screenshots_ui"
        fname = f"aaaaaaaa{i:04x}_{1000000000000 + i}_1.png"
        p = sandbox / folder / fname
        im.save(p)
        report_items.append({
            "key": f"{folder}/{fname}",
            "folder": folder,
            "vlm_top1": "Ilustração" if i < 3 else "Screenshot",
            "vlm_ranked": ["Ilustração", "Outros"] if i < 3 else ["Screenshot", "Ilustração"],
            "vlm_relevance": "Relevante" if i < 3 else "Potencialmente relevante",
            "clip_top1": "Renderização 3D" if i == 0 else ("Ilustração" if i < 3 else "Screenshot"),
            "clip_top3": ["Renderização 3D", "Ilustração", "Screenshot"] if i == 0 else ["Ilustração", "Screenshot", "Outros"],
        })

        # Add exact duplicate for i==0
        if i == 0:
            dup_name = f"bbbbbbbb{i:04x}_9000000000001_1.png"
            (sandbox / folder / dup_name).write_bytes(p.read_bytes())
            report_items.append({**report_items[-1], "key": f"{folder}/{dup_name}"})

        # Add same post_id sibling for i==3
        if i == 3:
            sib_name = f"cccccccc{i:04x}_{1000000000000 + i}_2.png"
            im_sib = im.copy()
            ImageDraw.Draw(im_sib).rectangle((0, 0, 80, 80), fill=(0, 0, 0))
            im_sib.save(sandbox / folder / sib_name)
            report_items.append({**report_items[-1], "key": f"{folder}/{sib_name}"})

    rep_file = ws / "state" / "beaverai_vs_clip_report.json"
    rep_file.parent.mkdir(parents=True, exist_ok=True)
    rep_file.write_text(json.dumps({"items": report_items}), encoding="utf-8")

    app = create_app(ws)
    with TestClient(app) as client:
        r = client.post("/api/eval/splits/build", json={"total_sample_clusters": 10, "phash_threshold": 8, "seed": 42})
        assert r.status_code == 200
        audit = r.json()
        assert audit["total_files_audited"] == 8
        assert audit["exact_sha256_merges"] == 1
        assert audit["post_id_sibling_merges"] == 1
        assert audit["independent_clusters_total"] == 6
        assert audit["zero_leakage_verified"] is True

        gt = client.get("/api/eval/ground-truth").json()
        assert gt["stats"]["total"] == 6
        cid = gt["items"][0]["cluster_id"]

        lbl = client.post(
            "/api/eval/ground-truth/label",
            json={
                "cluster_id": cid,
                "container_type": "direct_canvas",
                "content_types": ["illustration"],
                "techniques": ["digital_2d"],
                "relevance_illustration_2d": "relevant",
                "annotator": "pytest",
            },
        )
        assert lbl.status_code == 200
        assert lbl.json()["item"]["container_type"] == "direct_canvas"


def test_sift_subimage_matching_and_smart_crop_lineage_rollback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "ws"
    stage = tmp_path / "stage"
    stage.mkdir()

    framed = _make_framed_screenshot(stage / "mobile_art.png")
    orig_bytes = framed.read_bytes()

    # Create a cropped version representing the inner artwork alone -> SIFT must match it!
    crop_only = tmp_path / "crop_only.png"
    img = cv2.imread(str(framed))
    cv2.imwrite(str(crop_only), img[180:1020, 30:870])
    sift_res = compute_local_feature_match(framed, crop_only, min_inliers=12)
    assert sift_res["detector"] in ("SIFT", "ORB")
    assert sift_res["is_subimage_match"] is True
    assert sift_res["ransac_inliers"] >= 12

    app = create_app(ws)
    ctx = app.state.ctx
    ctx.ingestor.ingest_staging_dir(
        stage,
        platform="x",
        source_url="https://x.com/testartist",
        job_id="j_sc",
        item_id=1,
    )
    aid = ctx.db.one("SELECT id, sha256, path FROM assets LIMIT 1")["id"]
    orig_asset_row = ctx.db.one("SELECT sha256, path FROM assets WHERE id=?", (aid,))
    orig_sha = orig_asset_row["sha256"]
    orig_path = Path(orig_asset_row["path"])

    # Mock fast resident classifier to test deterministic DAG + Smart Crop + Abstention without GPU load
    def _fake_prefly(image_path: Path, device: str = "auto"):
        if "_crop" in image_path.name:
            return {
                "scores": {"Realartworks": 0.96, "screenshots_ui": 0.02},
                "ranked_categories": [{"category": "Realartworks", "prob": 0.96}],
                "per_model": {},
            }
        return {
            "scores": {"Realartworks": 0.72, "screenshots_ui": 0.85},
            "ranked_categories": [
                {"category": "screenshots_ui", "prob": 0.85},
                {"category": "Realartworks", "prob": 0.72},
            ],
            "per_model": {},
        }

    with TestClient(app) as client:
        with patch.object(ctx.vram_pool, "infer_domain_classifier", side_effect=_fake_prefly), \
             patch.object(ctx.model_runner, "invoke", return_value={"ok": True, "latency_ms": 5.0, "results": [{"lines": [], "detections": []}]}):
            cls_res = client.post(
                "/api/vision/classify",
                json={"asset_id": aid, "enable_hydra": False, "enable_smart_crop": True},
            )
            assert cls_res.status_code == 200
            cbody = cls_res.json()
            assert cbody["axes"]["container"]["label"] == "ui_screenshot"
            assert "illustration" in cbody["axes"]["active_contents"]
            assert cbody["axes"]["relevance"]["decision"] == "recoverable_by_crop"
            assert cbody["smart_crop_proposal"]["eligible"] is True

        # Check review queue populated
        rq = client.get("/api/review-queue?status=pending&kind=smart_crop_approval").json()
        assert rq["total"] == 1

        # Approve Smart Crop -> Copy-on-Write into library/derived/smart_crop/
        dec = client.post(
            "/api/smart-crop/decide",
            json={"asset_id": aid, "action": "approve", "resolved_by": "pytest"},
        )
        assert dec.status_code == 200
        dbody = dec.json()
        assert dbody["ok"] is True
        derived_path = Path(dbody["applied"]["derived_path"])
        assert derived_path.is_file()
        assert "derived/smart_crop" in str(derived_path)
        # Original file MUST remain completely intact!
        assert orig_path.is_file()
        assert orig_path.read_bytes() == orig_bytes

        # Inspect lineage -> 2 versions (`original` + `smart_crop`)
        lin = client.get(f"/api/assets/{aid}/versions").json()
        assert len(lin["versions"]) == 2
        assert lin["versions"][0]["transform_kind"] == "original"
        assert lin["versions"][1]["transform_kind"] == "smart_crop"
        assert lin["versions"][1]["is_active"] == 1

        # 1-click Rollback -> restores original sha256 & path
        rb = client.post(f"/api/assets/{aid}/rollback", json={"target_sha256": "", "approved_by": "pytest"})
        assert rb.status_code == 200
        assert rb.json()["restored_sha256"] == orig_sha
        assert Path(rb.json()["restored_path"]) == orig_path

        # Verify MCP server exposes all new tools and review queue resource
        mcp = build_mcp_server(ws)

        async def _check_mcp():
            from fastmcp import Client as MCPClient

            async with MCPClient(mcp) as mclient:
                tools = {t.name for t in await mclient.list_tools()}
                assert {
                    "curator_multimodal_classify",
                    "curator_review_queue",
                    "curator_smart_crop_propose",
                    "curator_smart_crop_decide",
                    "curator_asset_lineage",
                    "curator_eval_ground_truth",
                    "curator_retention_purge",
                }.issubset(tools)
                res_uris = {str(r.uri) for r in await mclient.list_resources()}
                assert "curator://review/queue" in res_uris

        asyncio.run(_check_mcp())


def test_target_resolution_768_upscale_meme_and_selective_retention(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "ws"
    app = create_app(ws)
    ctx = app.state.ctx

    with TestClient(app) as client:
        # 1. Default illustration_2d target_resolution is 768, upscale_mode is 'none'
        cfg = client.get("/api/settings").json()
        assert cfg["curation"]["profiles"]["illustration_2d"]["target_resolution"] == 768
        assert cfg["curation"]["profiles"]["illustration_2d"]["upscale_mode"] == "none"

        # 2. Smart Crop on 420x420 inner artwork (< 768) is NOT rejected as below-target
        stage = tmp_path / "stage_small"
        stage.mkdir()
        framed = tmp_path / "framed_small.png"
        canvas = np.full((600, 600, 3), 245, dtype=np.uint8)
        canvas[:90, :] = (18, 20, 26)
        canvas[510:, :] = (18, 20, 26)
        rng = np.random.default_rng(21)
        art = rng.integers(30, 230, size=(420, 560, 3), dtype=np.uint8)
        canvas[90:510, 20:580] = art
        cv2.imwrite(str(framed), canvas)

        prop_orig = client.post(
            "/api/smart-crop/propose",
            json={"path": str(framed), "target_resolution": 768, "upscale_mode": "none"},
        )
        assert prop_orig.status_code == 200
        po = prop_orig.json()
        assert po["eligible"] is True
        assert po["below_target_resolution"] is True
        assert po["resize_method"] == "none"
        assert po["upscale_applied"] is False
        assert min(po["crop_width"], po["crop_height"]) < 768

        # Optional user-requested upscaling to target_resolution=768 registers resize_method='lanczos'
        prop_up = client.post(
            "/api/smart-crop/propose",
            json={"path": str(framed), "target_resolution": 768, "upscale_mode": "lanczos_if_below_target"},
        )
        assert prop_up.status_code == 200
        pu = prop_up.json()
        assert pu["eligible"] is True
        assert pu["upscale_applied"] is True
        assert pu["resize_method"] == "lanczos"
        assert min(pu["crop_width"], pu["crop_height"]) == 768

        # 3. Meme with illustration signal is preserved as potentially_relevant (not discarded blindly)
        meme_img = stage / "meme_art.png"
        cv2.imwrite(str(meme_img), canvas)
        ctx.ingestor.ingest_staging_dir(stage, platform="x", source_url="https://x.com/meme", job_id="j_m", item_id=1)
        aid = ctx.db.one("SELECT id FROM assets LIMIT 1")["id"]

        def _fake_meme_prefly(image_path: Path, device: str = "auto"):
            return {
                "scores": {"Realartworks": 0.56, "memes_comics_shitpost": 0.88},
                "ranked_categories": [
                    {"category": "memes_comics_shitpost", "prob": 0.88},
                    {"category": "Realartworks", "prob": 0.56},
                ],
                "per_model": {},
            }

        with patch.object(ctx.vram_pool, "infer_domain_classifier", side_effect=_fake_meme_prefly), \
             patch.object(ctx.model_runner, "invoke", return_value={"ok": True, "latency_ms": 2.0, "results": [{"lines": [], "detections": []}]}):
            mres = client.post(
                "/api/vision/classify",
                json={"asset_id": aid, "enable_hydra": False, "enable_smart_crop": False},
            )
            assert mres.status_code == 200
            assert mres.json()["axes"]["relevance"]["decision"] == "potentially_relevant"

        # 4. Selective retention: deletion blocked without permission, succeeds with allow_delete=True
        blocked = client.post("/api/retention/purge", json={"asset_ids": [aid], "category": "Meme", "allow_delete": False})
        assert blocked.status_code == 403

        purged = client.post("/api/retention/purge", json={"asset_ids": [aid], "category": "Meme", "allow_delete": True})
        assert purged.status_code == 200
        assert purged.json()["purged_count"] == 1
        assert purged.json()["purged"][0]["phash"] is not None

        # Re-ingesting a slightly recompressed/resized variant of the purged meme is blocked by pHash tombstone!
        stage2 = tmp_path / "stage_reingest"
        stage2.mkdir()
        variant_path = stage2 / "meme_art_recompressed.jpg"
        cv2.imwrite(str(variant_path), cv2.resize(canvas, (540, 540)), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        ing2 = ctx.ingestor.ingest_staging_dir(stage2, platform="x", source_url="https://x.com/meme2", job_id="j_m2", item_id=2)
        assert ing2["new_assets"] == 0
        assert ing2["duplicate_assets"] == 1
        audit_row = ctx.db.one("SELECT action, category FROM retention_audit_log WHERE action='skipped_on_reingest'")
        assert audit_row is not None
        assert audit_row["category"] == "Meme"


def test_fsr_upscaler_environment_and_endpoint(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "ws"
    # Seed a stub FidelityFX_CLI.exe in the isolated test workspace (external binary is not bundled in git)
    fsr_exe = ws / "tools" / "sd-webui-fsr-integration-for-neo" / "FidelityFX-CLI" / "FidelityFX_CLI.exe"
    fsr_exe.parent.mkdir(parents=True, exist_ok=True)
    fsr_exe.write_bytes(b"MZ" + b"\x00" * 4096)
    app = create_app(ws)

    with TestClient(app) as client:
        # 1. fsr_upscaler appears inside Environments (/api/models/catalog)
        cat = client.get("/api/models/catalog").json()
        env_ids = {e["id"] for e in cat["environments"]}
        assert "fsr_upscaler" in env_ids
        fsr_env = next(e for e in cat["environments"] if e["id"] == "fsr_upscaler")
        assert fsr_env["exe_exists"] is True

        # 2. Upscale engines endpoint reports fsr-cas-cpu and fsr-1.0
        eng = client.get("/api/upscale/engines").json()
        eng_ids = {e["id"] for e in eng["engines"]}
        assert {"fsr-cas-cpu", "fsr-1.0", "lanczos", "bicubic"}.issubset(eng_ids)

        # 3. POST /api/upscale executes FSR CAS + optional color_boost (mocking wine binary subprocess)
        sample = tmp_path / "lowres.png"
        Image.new("RGB", (128, 128), (90, 140, 210)).save(sample)

        def _fake_wine_run(cmd, *a, **kw):
            # cmd[-2] = in.png, cmd[-1] = out.png
            out_p = Path(cmd[-1])
            Image.new("RGB", (256, 256), (95, 145, 215)).save(out_p, format="PNG")
            m = type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()
            return m

        with patch("curator.vision.upscaler.shutil.which", return_value="/usr/bin/wine"), \
             patch("curator.vision.upscaler.subprocess.run", side_effect=_fake_wine_run):
            res = client.post(
                "/api/upscale",
                json={"path": str(sample), "engine": "fsr-1.0", "scale": 2, "sharpness": 0.9, "color_boost": True},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["ok"] is True
            assert body["engine"] == "fsr-1.0"
            assert body["orig_size"] == [128, 128]
            assert body["new_size"] == [256, 256]
            assert body["color_boost"] is True
            assert Path(body["output_path"]).is_file()

        # 4. POST /api/models/fsr/install downloads & extracts FidelityFX_CLI.exe via UI button
        import io
        import zipfile

        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("FidelityFX_CLI.exe", b"MZ-dummy-fsr")
        fake_http_resp = type("Resp", (), {"content": zbuf.getvalue(), "raise_for_status": lambda self: None})()

        with patch("curator.vision.upscaler.FSR_CLI_SHA256", new=__import__("hashlib").sha256(zbuf.getvalue()).hexdigest()), \
             patch("httpx.Client") as mock_http:
            mock_http.return_value.__enter__.return_value.get.return_value = fake_http_resp
            inst = client.post("/api/models/fsr/install")
            assert inst.status_code == 200
            ibody = inst.json()
            assert ibody["install"]["exe_exists"] is True
            assert (ws / "tools" / "sd-webui-fsr-integration-for-neo" / "FidelityFX-CLI" / "FidelityFX_CLI.exe").is_file()


def test_watermark_directories_and_batch_apply_with_samples(tmp_path: Path, monkeypatch):
    import time
    import numpy as np

    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "ws"
    sample_dir = ws / "library" / "raw" / "pawchive" / "TestArtist" / "subset_01"
    sample_dir.mkdir(parents=True)
    img_path = sample_dir / "art_01.png"
    Image.new("RGB", (512, 512), (100, 150, 200)).save(img_path)
    img_path.with_suffix(".txt").write_text("1girl, solo", encoding="utf-8")

    app = create_app(ws)
    ctx = app.state.ctx

    def _fake_process(src_path: Path, *, conf: float, pad: int, yolo, sess):
        arr = np.full((512, 512, 3), 120, dtype=np.uint8)
        return {
            "img_bgr": arr,
            "vis": arr,
            "clean": arr + 10,
            "boxes": [{"conf": 0.91, "xyxy": [10, 10, 120, 40]}],
            "w": 512,
            "h": 512,
        }

    with TestClient(app) as client:
        dres = client.get("/api/watermark/directories").json()
        assert len(dres["directories"]) == 1
        assert dres["directories"][0]["rel_path"] == "pawchive/TestArtist/subset_01"
        assert dres["directories"][0]["image_count"] == 1

        with patch.object(ctx.watermark_qa, "_ensure_models", return_value=(None, None)), \
             patch.object(ctx.watermark_qa, "_process_single_image", side_effect=_fake_process):
            ares = client.post(
                "/api/watermark/apply",
                json={
                    "directories": ["pawchive/TestArtist/subset_01"],
                    "output_mode": "derived_folder",
                    "sample_count": 4,
                },
            )
            assert ares.status_code == 200

            for _ in range(30):
                st = client.get("/api/watermark/apply/status").json()
                if st["status"] in ("completed", "error"):
                    break
                time.sleep(0.05)

            assert st["status"] == "completed"
            assert st["cleaned_count"] == 1
            derived_out = ws / "library" / "derived" / "watermark_cleaned" / "pawchive" / "TestArtist" / "subset_01" / "art_01.png"
            assert derived_out.is_file()
            assert derived_out.with_suffix(".txt").is_file()
            # QA samples automatically staged for visual inspection
            qa_list = client.get("/api/watermark/list").json()
            assert len(qa_list["items"]) == 1
            assert qa_list["items"][0]["cleaned_path"] == str(derived_out)


def test_metagroups_regex_rules_presets_and_batch_actions(tmp_path: Path, monkeypatch):
    from curator.vision.metagroups import parse_rule_query

    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "ws"
    app = create_app(ws)
    ctx = app.state.ctx

    # 1. Verify PT/EN regex parser rules
    r1 = parse_rule_query("traga todas as imagens com resolução superior a 1024")
    assert r1["parsed_filters"]["res_mode"] == "above"
    assert r1["parsed_filters"]["res_threshold"] == 1024

    r2 = parse_rule_query("coloque todas as imagens do X marcadas como memes para análise")
    assert r2["parsed_filters"]["platform"] == "x"
    assert r2["parsed_filters"]["visual_category"] == "Meme"
    assert r2["suggested_action"] == "send_to_review"

    r3 = parse_rule_query("images from pixiv classified as illustration below 512px")
    assert r3["parsed_filters"]["platform"] == "pixiv"
    assert r3["parsed_filters"]["visual_category"] == "Ilustração"
    assert r3["parsed_filters"]["res_mode"] == "below"
    assert r3["parsed_filters"]["res_threshold"] == 512

    # 2. Seed assets (one high-res X meme, one low-res pawchive illustration)
    st_x = tmp_path / "st_x"
    st_x.mkdir()
    Image.new("RGB", (1280, 1280), (200, 80, 80)).save(st_x / "x_meme.png")
    ctx.ingestor.ingest_staging_dir(st_x, platform="x", source_url="https://x.com/memer", job_id="jx", item_id=1)

    st_pw = tmp_path / "st_pw"
    st_pw.mkdir()
    Image.new("RGB", (320, 320), (80, 180, 80)).save(st_pw / "small_art.png")
    ctx.ingestor.ingest_staging_dir(st_pw, platform="pawchive", source_url="https://pawchive.com/a", job_id="jp", item_id=2)

    assets = {Path(r["path"]).name: r["id"] for r in ctx.db.query("SELECT id, path FROM assets")}
    x_id = next(v for k, v in assets.items() if "x_meme" in k)
    pw_id = next(v for k, v in assets.items() if "small_art" in k)

    ctx.db.execute(
        "INSERT INTO asset_classifications(asset_id, visual_category, dataset_relevance, confidence, source, updated_at) "
        "VALUES (?, 'Meme', 'Potencialmente relevante', 0.9, 'test', '2026-12-28T00:00:00Z')",
        (x_id,),
    )
    ctx.db.execute(
        "INSERT INTO asset_classifications(asset_id, visual_category, dataset_relevance, confidence, source, updated_at) "
        "VALUES (?, 'Ilustração', 'Relevante', 0.95, 'test', '2026-12-28T00:00:00Z')",
        (pw_id,),
    )

    with TestClient(app) as client:
        # Query via regex rule: resolution > 1024
        q_hi = client.post("/api/metagroups/query", json={"rule_text": "traga todas as imagens com resolução superior a 1024"}).json()
        assert q_hi["asset_ids"] == [x_id]

        # Query via preset: low_res_below_512
        q_lo = client.post("/api/metagroups/query", json={"preset_id": "low_res_below_512"}).json()
        assert q_lo["asset_ids"] == [pw_id]

        # Apply batch action on X memes -> send_to_review
        ap_rev = client.post(
            "/api/metagroups/apply",
            json={"action": "send_to_review", "rule_text": "coloque todas as imagens do X marcadas como memes para análise"},
        ).json()
        assert ap_rev["ok"] is True
        assert ap_rev["processed"] == 1

        rq = client.get("/api/review-queue?status=pending&kind=metagroup_analysis").json()
        assert rq["total"] == 1
        assert rq["items"][0]["asset_id"] == x_id

        # Apply batch action: create_subset via MCP tool curator_metagroup
        mcp = build_mcp_server(ws)

        async def _check_mcp_mg():
            from fastmcp import Client as MCPClient

            async with MCPClient(mcp) as mc:
                res = await mc.call_tool(
                    "curator_metagroup",
                    {"mode": "apply", "preset_id": "x_memes", "action": "create_subset", "action_params": {"name": "x_memes_review"}},
                )
                txt = res.content[0].text if hasattr(res, "content") else res[0].text
                data = json.loads(txt)
                assert data["ok"] is True
                assert data["processed"] == 1

        asyncio.run(_check_mcp_mg())

        # Save reusable custom rule, combine presets with OR, and preview with dry_run=True
        sr = client.post(
            "/api/metagroups/rules",
            json={
                "name": "pawchive_art_rule",
                "rule_text": "imagens do pawchive marcadas como ilustração",
                "default_action": "create_subset",
            },
        ).json()
        assert sr["ok"] is True

        comb_or = client.post(
            "/api/metagroups/query",
            json={"preset_ids": ["x_memes", "pawchive_art_rule"], "combine_mode": "OR"},
        ).json()
        assert set(comb_or["asset_ids"]) == {x_id, pw_id}

        dry = client.post(
            "/api/metagroups/apply",
            json={"preset_id": "pawchive_art_rule", "action": "create_subset", "dry_run": True},
        ).json()
        assert dry["dry_run"] is True
        assert dry["would_process"] == 1

        del_r = client.delete("/api/metagroups/rules/pawchive_art_rule").json()
        assert del_r["ok"] is True
