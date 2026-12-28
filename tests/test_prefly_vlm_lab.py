"""Unit tests for Pre-Fly VLM Dataset Lab:
- Ranked preference JSON parsing (`ranked_categories` ordered from most to least fitting)
- Automated Local VLM 2-pass sidecar generation (`.txt` description + ranked `.json` + `multilabel_manifest.json`)
- Multi-label (`Sigmoid`) & Multi-class (`Softmax`) training endpoints and inference compatibility.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from curator.app import create_app
from curator.prefly_trainer import _normalize_openai_v1_url, _parse_ranked_json


def test_ranked_preference_json_parser_and_url_normalizer():
    assert _normalize_openai_v1_url("http://172.26.202.144:1234") == "http://172.26.202.144:1234/v1"
    assert _normalize_openai_v1_url("http://172.26.202.144:1234/v1/") == "http://172.26.202.144:1234/v1"

    classes = ["Realartworks", "photos_animals", "photos_people_irl", "screenshots_ui"]
    raw_resp = json.dumps({
        "ranked_categories": [
            {"category": "photos_people_irl", "score": 0.28},
            {"category": "photos_animals", "score": 0.96},
            {"category": "screenshots_ui", "score": 0.05},
        ],
        "reason": "Real photograph of a dog outdoors.",
    })
    parsed = _parse_ranked_json(raw_resp, classes)
    assert parsed["ok"] is True
    assert parsed["ranked_categories"][0]["category"] == "photos_animals"
    assert parsed["ranked_categories"][0]["score"] == 0.96
    assert parsed["ranked_categories"][1]["category"] == "photos_people_irl"


def test_vlm_lab_analyze_and_ranked_manifest_generation(tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        # Seed minimal prefly_by_category folders
        ds = ws_dir / "sandbox" / "prefly_by_category"
        (ds / "Realartworks").mkdir(parents=True)
        (ds / "photos_animals").mkdir(parents=True)
        (ds / "screenshots_ui").mkdir(parents=True)

        dog_img = ds / "photos_animals" / "dog_01.jpg"
        Image.new("RGB", (256, 256), (120, 90, 60)).save(dog_img)

        art_img = ds / "Realartworks" / "painting_01.jpg"
        Image.new("RGB", (256, 256), (60, 120, 200)).save(art_img)

        # Register local provider (inkling-2-mini-uncensored at :1234 without /v1)
        p_res = client.post("/api/providers", json={
            "name": "Local LM Studio",
            "provider_type": "local_openai",
            "location": "local",
            "base_url": "http://172.26.202.144:1234",
            "model_id": "inkling-2-mini-uncensored",
        }).json()["provider"]

        async def fake_post(self, url: str, **kwargs):
            payload = kwargs.get("json") or {}
            is_json_pass = "response_format" in payload
            resp = MagicMock()
            resp.status_code = 200
            if not is_json_pass:
                resp.json.return_value = {
                    "choices": [{"message": {"content": "A real photograph of a dog sitting in a park."}}]
                }
            else:
                resp.json.return_value = {
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "ranked_categories": [
                                    {"category": "photos_animals", "score": 0.95},
                                    {"category": "photos_people_irl", "score": 0.62},
                                    {"category": "screenshots_ui", "score": 0.05},
                                ],
                                "reason": "Animal photo with an IRL scene.",
                            })
                        }
                    }]
                }
            return resp

        with patch("curator.prefly_trainer.httpx.AsyncClient.post", new=fake_post):
            st = client.post("/api/prefly/lab/analyze", json={
                "provider_id": p_res["id"],
                "overwrite": True,
                "secondary_threshold": 0.55,
            })
            assert st.status_code == 200

            for _ in range(30):
                cur = client.get("/api/prefly/lab/status").json()
                if cur["vlm"]["status"] in ("completed", "error"):
                    break
                time.sleep(0.1)

        assert cur["vlm"]["status"] == "completed"
        assert cur["vlm_report"]["succeeded"] == 2
        assert dog_img.with_suffix(".txt").exists()
        dog_meta = json.loads(dog_img.with_suffix(".json").read_text(encoding="utf-8"))
        assert dog_meta["ranked_categories"][0]["category"] == "photos_animals"
        assert dog_meta["model"] == "inkling-2-mini-uncensored"

        manifest_path = ds / "multilabel_manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert len(manifest) == 2


def test_vlm_lab_stop_endpoints(tmp_path: Path):
    import asyncio

    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        ds = ws_dir / "sandbox" / "prefly_by_category"
        (ds / "Realartworks").mkdir(parents=True)
        (ds / "photos_animals").mkdir(parents=True)
        Image.new("RGB", (128, 128), (10, 20, 30)).save(ds / "Realartworks" / "a.jpg")
        Image.new("RGB", (128, 128), (30, 20, 10)).save(ds / "photos_animals" / "b.jpg")

        p_res = client.post("/api/providers", json={
            "name": "Local LM Studio",
            "provider_type": "local_openai",
            "base_url": "http://172.26.202.144:1234",
            "model_id": "inkling-2-mini-uncensored",
        }).json()["provider"]

        async def slow_post(self, url: str, **kwargs):
            await asyncio.sleep(0.4)
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
            return r

        with patch("curator.prefly_trainer.httpx.AsyncClient.post", new=slow_post):
            client.post("/api/prefly/lab/analyze", json={"provider_id": p_res["id"], "overwrite": True})
            time.sleep(0.05)
            stop_r = client.post("/api/prefly/lab/analyze/stop")
            assert stop_r.status_code == 200
            for _ in range(30):
                cur = client.get("/api/prefly/lab/status").json()
                if cur["vlm"]["status"] != "running":
                    break
                time.sleep(0.05)
            assert cur["vlm"]["status"] == "cancelled"

        # Stop training endpoint works cleanly even when idle/after request
        t_stop = client.post("/api/prefly/lab/train/stop")
        assert t_stop.status_code == 200

        # Stop Pre-Fly inference endpoint works cleanly
        p_stop = client.post("/api/prefly/stop")
        assert p_stop.status_code == 200
        assert "status" in p_stop.json()


def test_prefly_batch_size_default_and_persistence(tmp_path: Path):
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        st0 = client.get("/api/prefly/status").json()
        assert st0["default_batch_size"] == 64

        client.patch("/api/settings", json={"prefly": {"batch_size": 128}})
        st1 = client.get("/api/prefly/status").json()
        assert st1["default_batch_size"] == 128

        # Clamps out-of-range settings safely
        client.patch("/api/settings", json={"prefly": {"batch_size": 2048}})
        st2 = client.get("/api/prefly/status").json()
        assert st2["default_batch_size"] == 512

