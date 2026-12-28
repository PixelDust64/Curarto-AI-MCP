from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from curator.alerts import Alerts
from curator.collect.classifier import classify_url
from curator.collect.credentials import CredentialManager
from curator.collect.hf_runner import parse_hf_dataset_url, run_huggingface_item
from curator.collect.platforms import PlatformRegistry
from curator.config import Settings
from curator.db import Database, now_iso
from curator.events import EventBus
from curator.ingest import Ingestor
from curator.jobs import JobManager
from curator.workspace import Workspace


def _make_png_bytes(color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_env(tmp_path: Path):
    settings = Settings(workspace=tmp_path / "ws")
    ws = Workspace(settings)
    ws.ensure()
    db = Database(settings.db_path)
    platforms = PlatformRegistry(ws.p("config"))
    creds = CredentialManager(ws, db, platforms)
    bus = EventBus()
    ingestor = Ingestor(ws, db, bus)
    return ws, db, platforms, creds, settings, ingestor


def test_huggingface_url_classification_and_parsing():
    c1 = classify_url("https://huggingface.co/datasets/animelover/danbooru2023")
    assert c1.platform == "huggingface"
    assert c1.engine == "huggingface"
    assert c1.kind == "collection"
    assert c1.identifier == "animelover/danbooru2023"

    c2 = classify_url("https://hf.co/datasets/org-name/my-ds/tree/main/images/sub")
    assert c2.platform == "huggingface"
    assert c2.engine == "huggingface"
    assert c2.identifier == "org-name/my-ds"

    parsed = parse_hf_dataset_url(c2.normalized_url)
    assert parsed == {
        "repo_id": "org-name/my-ds",
        "revision": "main",
        "subpath": "images/sub",
    }

    c3 = classify_url("https://huggingface.co/datasets/user/ds/viewer/default/train")
    assert c3.platform == "huggingface"
    assert c3.identifier == "user/ds"


def test_huggingface_credential_validation(tmp_path: Path, monkeypatch):
    _, _, _, creds, _, _ = _make_env(tmp_path)

    class _FakeHfApiValid:
        def __init__(self, token=None):
            self.token = token

        def whoami(self):
            return {"name": "hf_tester", "auth": {"accessToken": {"role": "read"}}}

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApiValid)
    row = creds.add(platform="huggingface", name="my-hf-read", cred_type="api_key", api_key="hf_validtoken123")
    assert row["status"] == "valid"
    assert row["check"]["hf_user"] == "hf_tester"

    class _FakeHfApi401:
        def __init__(self, token=None):
            pass

        def whoami(self):
            raise RuntimeError("401 Client Error: Invalid user token")

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi401)
    bad = creds.add(platform="huggingface", name="bad-hf", cred_type="api_key", api_key="hf_badtoken")
    assert bad["status"] == "invalid"
    assert "401" in bad["check"]["error"]


def test_hf_runner_direct_media_and_token_forwarding(tmp_path: Path, monkeypatch):
    ws, db, platforms, creds, settings, ingestor = _make_env(tmp_path)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: SimpleNamespace(whoami=lambda: {"name": "u"}))
    cred_row = creds.add(platform="huggingface", name="hf-read", cred_type="api_key", api_key="hf_secret_read_token")
    cand = creds.candidates_for_platform("huggingface")[0]

    src_dir = tmp_path / "remote_hf"
    src_dir.mkdir()
    (src_dir / "img1.png").write_bytes(_make_png_bytes((10, 20, 30)))
    (src_dir / "img1.txt").write_text("1girl, blue sky", encoding="utf-8")
    (src_dir / "img2.png").write_bytes(_make_png_bytes((40, 50, 60)))

    seen_tokens: list[str | None] = []

    class _FakeHfApi:
        def __init__(self, token=None):
            seen_tokens.append(token)

        def list_repo_tree(self, **kwargs):
            return [
                SimpleNamespace(path="train/img1.png", size=120),
                SimpleNamespace(path="train/img1.txt", size=20),
                SimpleNamespace(path="train/img2.png", size=120),
            ]

    def _fake_download(*, repo_id, filename, repo_type, revision, token, local_dir):
        seen_tokens.append(token)
        name = Path(filename).name
        out = Path(local_dir) / name
        out.write_bytes((src_dir / name).read_bytes())
        return str(out)

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)

    job_id = "job_hf_direct"
    ws.job_dir("sandbox", job_id)
    db.execute(
        "INSERT INTO jobs(id, kind, name, status, options_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (job_id, "collect", "hf-direct", "running", "{}", now_iso(), now_iso()),
    )
    item_id = db.execute(
        """INSERT INTO job_items(job_id, seq, url, normalized_url, platform, kind, identifier, engine, options_json, status)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (job_id, 1, "https://huggingface.co/datasets/org/direct-ds", "https://huggingface.co/datasets/org/direct-ds",
         "huggingface", "collection", "org/direct-ds", "huggingface", "{}", "running"),
    )
    item = db.one("SELECT * FROM job_items WHERE id=?", (item_id,))

    res = run_huggingface_item(
        ws=ws, settings=settings, ingestor=ingestor, job_id=job_id, item=item,
        platform_cfg=platforms.get("huggingface"), credential=cand,
        options={"max_items": 10}, cancel_event=threading.Event(),
        log_cb=lambda *_a: None,
    )
    assert res.ok is True
    assert res.downloaded == 2
    assert all(t == "hf_secret_read_token" for t in seen_tokens)
    assert db.one("SELECT COUNT(*) AS c FROM assets")["c"] == 2
    assert cred_row["id"] == cand["id"]


def test_hf_runner_parquet_extraction_respects_max_items(tmp_path: Path, monkeypatch):
    ws, db, platforms, _, settings, ingestor = _make_env(tmp_path)

    pq_file = tmp_path / "train-00000.parquet"
    table = pa.table({
        "image": [
            {"bytes": _make_png_bytes((200, 10, 10)), "path": "a.png"},
            {"bytes": _make_png_bytes((10, 200, 10)), "path": "b.png"},
            {"bytes": _make_png_bytes((10, 10, 200)), "path": "c.png"},
        ],
        "caption": ["red square", "green square", "blue square"],
    })
    pq.write_table(table, pq_file)

    class _FakeHfApi:
        def __init__(self, token=None):
            pass

        def list_repo_tree(self, **kwargs):
            return [SimpleNamespace(path="data/train-00000.parquet", size=pq_file.stat().st_size)]

    def _fake_download(*, repo_id, filename, repo_type, revision, token, local_dir):
        out = Path(local_dir) / Path(filename).name
        out.write_bytes(pq_file.read_bytes())
        return str(out)

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)

    job_id = "job_hf_pq"
    ws.job_dir("sandbox", job_id)
    db.execute(
        "INSERT INTO jobs(id, kind, name, status, options_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (job_id, "collect", "hf-pq", "running", "{}", now_iso(), now_iso()),
    )
    item_id = db.execute(
        """INSERT INTO job_items(job_id, seq, url, normalized_url, platform, kind, identifier, engine, options_json, status)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (job_id, 1, "https://huggingface.co/datasets/org/pq-ds", "https://huggingface.co/datasets/org/pq-ds",
         "huggingface", "collection", "org/pq-ds", "huggingface", "{}", "running"),
    )
    item = db.one("SELECT * FROM job_items WHERE id=?", (item_id,))

    res = run_huggingface_item(
        ws=ws, settings=settings, ingestor=ingestor, job_id=job_id, item=item,
        platform_cfg=platforms.get("huggingface"), credential=None,
        options={"max_items": 2}, cancel_event=threading.Event(),
        log_cb=lambda *_a: None,
    )
    assert res.ok is True
    assert res.downloaded == 2
    assets = db.query("SELECT * FROM assets")
    assert len(assets) == 2
    origins = db.query("SELECT * FROM asset_origins")
    assert len(origins) == 2
    assert any("red square" in (o.get("text") or "") or "green square" in (o.get("text") or "") for o in origins)


def test_hf_runner_auth_and_gated_error_diagnosis(tmp_path: Path, monkeypatch):
    ws, db, platforms, creds, settings, ingestor = _make_env(tmp_path)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: SimpleNamespace(whoami=lambda: {"name": "u"}))
    creds.add(platform="huggingface", name="hf-token", cred_type="api_key", api_key="hf_tok")
    cand = creds.candidates_for_platform("huggingface")[0]

    class _FakeGatedApi:
        def __init__(self, token=None):
            pass

        def list_repo_tree(self, **kwargs):
            raise RuntimeError("403 Forbidden: Access to gated dataset is restricted")

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeGatedApi)
    job_id = "job_hf_err"
    ws.job_dir("sandbox", job_id)
    db.execute(
        "INSERT INTO jobs(id, kind, name, status, options_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (job_id, "collect", "hf-err", "running", "{}", now_iso(), now_iso()),
    )
    item_id = db.execute(
        """INSERT INTO job_items(job_id, seq, url, normalized_url, platform, kind, identifier, engine, options_json, status)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (job_id, 1, "https://huggingface.co/datasets/org/gated-ds", "https://huggingface.co/datasets/org/gated-ds",
         "huggingface", "collection", "org/gated-ds", "huggingface", "{}", "running"),
    )
    item = db.one("SELECT * FROM job_items WHERE id=?", (item_id,))

    res = run_huggingface_item(
        ws=ws, settings=settings, ingestor=ingestor, job_id=job_id, item=item,
        platform_cfg=platforms.get("huggingface"), credential=cand,
        options={}, cancel_event=threading.Event(),
        log_cb=lambda *_a: None,
    )
    assert res.ok is False
    assert res.diagnosis is not None
    assert res.diagnosis.kind == "forbidden"
    assert res.diagnosis.rotate_credential is True


def test_job_manager_dispatches_huggingface_with_credential(tmp_path: Path, monkeypatch):
    ws, db, platforms, creds, settings, ingestor = _make_env(tmp_path)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: SimpleNamespace(whoami=lambda: {"name": "u"}))
    creds.add(platform="huggingface", name="hf-main", cred_type="api_key", api_key="hf_job_token")

    captured: dict[str, str | None] = {}

    def _fake_runner(**kwargs):
        cred = kwargs.get("credential")
        captured["token"] = (cred or {}).get("data", {}).get("api_key")
        from curator.collect.gallery_dl_runner import RunResult
        return RunResult(ok=True, downloaded=3, duplicates=0, skipped=0)

    monkeypatch.setattr("curator.jobs.run_huggingface_item", _fake_runner)

    jm = JobManager(
        ws=ws, db=db, settings=settings, platforms=platforms,
        credentials=creds, ingestor=ingestor, alerts=Alerts(db, EventBus()), bus=EventBus(),
    )
    job = jm.create_collect_job(
        name="hf-job",
        urls=["https://huggingface.co/datasets/org/sample-ds"],
    )
    item = db.one("SELECT * FROM job_items WHERE job_id=?", (job["id"],))
    res = jm._execute_with_credential_fallback(
        item, platforms.get("huggingface"), {"max_items": 5}, threading.Event(), set(),
    )
    assert res.ok is True
    assert res.downloaded == 3
    assert captured["token"] == "hf_job_token"
