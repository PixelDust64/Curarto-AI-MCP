"""Tests for Agent-Callable Vision Models, Self-Test Engine, CLI subcommands, and CuratorAI MCP Server."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from curator.app import create_app
from curator.config import ROOT
from curator.mcp_server import build_mcp_server


def _make_sample_image(path: Path) -> Path:
    im = Image.new("RGB", (256, 256), (240, 242, 250))
    draw = ImageDraw.Draw(im)
    draw.rectangle((40, 40, 210, 200), fill=(60, 120, 200), outline=(10, 10, 20), width=3)
    draw.text((30, 215), "CURATOR TEST 2026", fill=(20, 20, 20))
    im.save(path, format="PNG")
    return path


def test_agent_manifest_and_callable_models_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "ws"
    app = create_app(ws)

    with TestClient(app) as client:
        # Register a provider via the official API so vlm-provider is ready in isolated ws
        r_prov = client.post(
            "/api/providers",
            json={
                "name": "Local Test VLM",
                "provider_type": "local_openai",
                "location": "local",
                "base_url": "http://127.0.0.1:1234/v1",
                "model_id": "test-vlm",
                "enabled": True,
            },
        )
        assert r_prov.status_code == 200
        prov_id = r_prov.json()["provider"]["id"]
        manifest = client.get("/api/agent/manifest").json()
        assert manifest["headless"] is True
        assert manifest["mcp_server"]["name"] == "CuratorAI"
        cap_ids = {c["id"] for c in manifest["capabilities"]}
        expected_caps = {
            "models.catalog",
            "models.callable",
            "models.invoke",
            "models.selftest",
            "providers.infer",
            "subsets.random_split",
            "aliases.list",
            "watermark.preview",
            "dedup.3level",
            "analytics.coverage",
            "pipeline.run",
        }
        assert expected_caps.issubset(cap_ids)

        # GET /api/models/callable lists all 20 callable models (16 vision + 4 classical ML)
        cal = client.get("/api/models/callable")
        assert cal.status_code == 200
        cdata = cal.json()
        assert cdata["total"] == 20
        model_ids = {m["id"] for m in cdata["models"]}
        assert {
            "domain-classifier",
            "aesthetic-quality",
            "redrocket-hydra-3.5",
            "jtp-3",
            "wd-v3-onnx",
            "yolo-v11-bbox",
            "yolo-character-face",
            "yolo11x-watermark",
            "lama-inpainting",
            "fsr-upscale",
            "sam-hq",
            "mediapipe-landmarks",
            "siglip2-embeddings",
            "dinov2-embeddings",
            "rapidocr",
            "vlm-provider",
            "random-forest-classifier",
            "knn-embedding-classifier",
            "isolation-forest-anomaly",
            "phash-perceptual-hash",
        } == model_ids
        assert all(m["script_exists"] for m in cdata["models"])

        # POST /api/models/selftest (mode=check verifies --help + weights on subset of models)
        st = client.post(
            "/api/models/selftest",
            json={"mode": "check", "model_ids": ["domain-classifier", "phash-perceptual-hash", "vlm-provider"]},
        )
        assert st.status_code == 200
        st_body = st.json()
        assert st_body["ok"] is True
        assert st_body["passed_count"] == 3

        # POST /api/models/{model_id}/invoke (live fast CPU OCR invocation + unknown model 404)
        sample = _make_sample_image(tmp_path / "ocr_sample.png")
        inv_404 = client.post("/api/models/nonexistent-model/invoke", json={"path": str(sample)})
        assert inv_404.status_code == 404

        inv_ocr = client.post(
            "/api/models/rapidocr/invoke",
            json={"path": str(sample), "device": "cpu"},
        )
        assert inv_ocr.status_code == 200
        ocr_body = inv_ocr.json()
        assert ocr_body["ok"] is True
        assert isinstance(ocr_body["results"], list)
        assert len(ocr_body["results"]) == 1

        # POST /api/providers/{provider_id}/infer (mocked httpx OpenAI-compatible VLM call)
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "model": "test-vlm",
            "choices": [{"message": {"content": '{"visual_category":"illustration","suitability":"relevant"}'}}],
        }
        with patch("curator.model_runner.httpx.Client") as mock_client_cls:
            mock_client_cls.return_value.__enter__.return_value.post.return_value = fake_resp
            vlm_res = client.post(
                "/api/providers/auto/infer",
                json={"prompt": "Classify this image", "path": str(sample), "max_tokens": 120},
            )
            assert vlm_res.status_code == 200
            vbody = vlm_res.json()
            assert vbody["ok"] is True
            assert vbody["provider_id"] == prov_id
            assert "illustration" in vbody["response"]


def test_headless_cli_model_list_and_selftest_check(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "cli_ws"

    proc_list = subprocess.run(
        [sys.executable, "-m", "curator", "model", "list", "--workspace", str(ws)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_list.returncode == 0
    listed = json.loads(proc_list.stdout)
    assert len(listed["models"]) == 20

    proc_st = subprocess.run(
        [
            sys.executable,
            "-m",
            "curator",
            "selftest",
            "--mode",
            "check",
            "--models",
            "domain-classifier",
            "phash-perceptual-hash",
            "--workspace",
            str(ws),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc_st.returncode == 0
    st_json = json.loads(proc_st.stdout)
    assert st_json["ok"] is True
    assert st_json["passed_count"] == 2


def test_curator_mcp_server_tools_and_resources(tmp_path: Path, monkeypatch):
    from fastmcp import Client

    monkeypatch.setenv("CURATOR_SKIP_TOOL_UPDATE", "1")
    ws = tmp_path / "mcp_ws"
    mcp = build_mcp_server(ws)

    # Seed one ingested image asset so MCP search/inspect/dedup/analytics tools operate on real DB data
    sample = _make_sample_image(tmp_path / "stage_img.png")
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "art_01.png").write_bytes(sample.read_bytes())

    app = create_app(ws)
    app.state.ctx.ingestor.ingest_staging_dir(
        stage,
        platform="pawchive",
        source_url="https://pawchive.com/artists/TestArtist",
        job_id="mcp_j1",
        item_id=1,
    )

    async def _exercise_mcp():
        async with Client(mcp) as client:
            tools = await client.list_tools()
            tool_names = {t.name for t in tools}
            expected_tools = {
                "curator_system_status",
                "curator_coverage_analytics",
                "curator_classify_urls",
                "curator_create_collect_job",
                "curator_job_control",
                "curator_search_assets",
                "curator_inspect_asset",
                "curator_manage_aliases",
                "curator_split_subsets",
                "curator_dedup_3level",
                "curator_list_vision_models",
                "curator_run_vision_model",
                "curator_vlm_analyze",
                "curator_watermark_preview",
                "curator_pipeline",
                "curator_selftest",
            }
            assert expected_tools.issubset(tool_names)

            resources = await client.list_resources()
            res_uris = {str(r.uri) for r in resources}
            assert {"curator://manifest", "curator://analytics/coverage", "curator://models/catalog"}.issubset(res_uris)

            # Read manifest resource
            manifest_res = await client.read_resource("curator://manifest")
            manifest_text = manifest_res[0].text if hasattr(manifest_res[0], "text") else str(manifest_res[0])
            manifest_obj = json.loads(manifest_text)
            assert manifest_obj["name"] == "CuratorAI"
            assert len(manifest_obj["callable_models"]) == 20

            # Call tools over MCP protocol
            st_call = await client.call_tool("curator_system_status", {})
            st_txt = st_call.content[0].text if hasattr(st_call, "content") else st_call[0].text
            st_data = json.loads(st_txt)
            assert st_data["ok"] is True
            assert st_data["counts"]["active_assets"] == 1

            cls_call = await client.call_tool(
                "curator_classify_urls",
                {"raw_text_or_urls": "https://huggingface.co/datasets/fancyfeast/joy-caption-pre-alpha https://x.com/artist"},
            )
            cls_txt = cls_call.content[0].text if hasattr(cls_call, "content") else cls_call[0].text
            cls_data = json.loads(cls_txt)
            assert cls_data["total"] == 2
            assert "huggingface" in cls_data["by_platform"]

            search_call = await client.call_tool("curator_search_assets", {"limit": 10})
            s_txt = search_call.content[0].text if hasattr(search_call, "content") else search_call[0].text
            s_data = json.loads(s_txt)
            assert s_data["total"] == 1
            aid = s_data["items"][0]["id"]

            insp_call = await client.call_tool("curator_inspect_asset", {"asset_id": aid})
            i_txt = insp_call.content[0].text if hasattr(insp_call, "content") else insp_call[0].text
            i_data = json.loads(i_txt)
            assert i_data["asset"]["id"] == aid

            self_call = await client.call_tool("curator_selftest", {"mode": "check", "model_ids": ["domain-classifier"]})
            sf_txt = self_call.content[0].text if hasattr(self_call, "content") else self_call[0].text
            sf_data = json.loads(sf_txt)
            assert sf_data["ok"] is True

    asyncio.run(_exercise_mcp())
