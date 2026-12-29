"""SQLite (WAL) com schema versionado por PRAGMA user_version."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,              -- queued|running|paused|needs_action|completed|failed|cancelled
    options_json TEXT NOT NULL DEFAULT '{}',
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    downloaded INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS job_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    url TEXT NOT NULL,
    normalized_url TEXT NOT NULL,
    platform TEXT NOT NULL,
    kind TEXT NOT NULL,
    identifier TEXT,
    engine TEXT NOT NULL,
    options_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued', -- queued|waiting|running|done|failed|needs_action|cancelled|skipped
    attempts INTEGER NOT NULL DEFAULT 0,
    credential_id INTEGER,
    downloaded INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    error_kind TEXT,
    last_error TEXT,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_items_job ON job_items(job_id, status);

CREATE TABLE IF NOT EXISTS job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    item_id INTEGER,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_logs_job ON job_logs(job_id, id);

CREATE TABLE IF NOT EXISTS credentials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    name TEXT NOT NULL,
    type TEXT NOT NULL,                -- cookies_file|cookies_browser|api_key|none
    priority INTEGER NOT NULL DEFAULT 100,
    enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'unknown', -- unknown|valid|warning|invalid|expired
    data_json TEXT NOT NULL DEFAULT '{}',
    check_json TEXT NOT NULL DEFAULT '{}',
    last_used_at TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS platform_state (
    platform TEXT PRIMARY KEY,
    paused INTEGER NOT NULL DEFAULT 0,
    cooldown_until REAL NOT NULL DEFAULT 0,
    reason TEXT,
    consecutive_errors INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,               -- info|warning|error|action
    kind TEXT NOT NULL,
    platform TEXT,
    job_id TEXT,
    item_id INTEGER,
    message TEXT NOT NULL,
    resolved INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256 TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL,
    media_type TEXT NOT NULL,
    ext TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS asset_origins (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    platform TEXT NOT NULL,
    author TEXT,
    post_id TEXT,
    post_url TEXT,
    source_url TEXT,
    posted_at TEXT,
    text TEXT,
    tags TEXT,
    file_path TEXT NOT NULL,
    metadata_path TEXT,
    job_id TEXT,
    item_id INTEGER,
    created_at TEXT NOT NULL,
    UNIQUE(asset_id, file_path)
);
CREATE INDEX IF NOT EXISTS ix_origins_platform ON asset_origins(platform, author);

CREATE TABLE IF NOT EXISTS booru_archive (
    platform TEXT NOT NULL,
    post_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (platform, post_id)
);

CREATE TABLE IF NOT EXISTS presets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,                -- link_list|booru_query
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tool_versions (
    name TEXT PRIMARY KEY,
    version TEXT,
    checked_at TEXT,
    status TEXT,
    message TEXT
);
"""

SCHEMA_V2 = """
ALTER TABLE assets ADD COLUMN subset_name TEXT;

CREATE TABLE IF NOT EXISTS seen_assets (
    sha256 TEXT PRIMARY KEY,
    platform TEXT,
    author TEXT,
    post_id TEXT,
    post_url TEXT,
    source_url TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    subset_name TEXT,
    last_path TEXT,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_seen_platform_post ON seen_assets(platform, post_id);
CREATE INDEX IF NOT EXISTS ix_seen_platform_url ON seen_assets(platform, post_url);

INSERT OR IGNORE INTO seen_assets(
    sha256, platform, author, post_id, post_url, source_url, status, subset_name, last_path, first_seen_at, updated_at
)
SELECT
    a.sha256,
    (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1),
    (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1),
    (SELECT ao.post_id FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1),
    (SELECT ao.post_url FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1),
    (SELECT ao.source_url FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1),
    a.status,
    a.subset_name,
    a.path,
    a.created_at,
    a.created_at
FROM assets a;

CREATE TABLE IF NOT EXISTS artist_entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL UNIQUE,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artist_aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id INTEGER NOT NULL REFERENCES artist_entities(id) ON DELETE CASCADE,
    platform TEXT NOT NULL DEFAULT '*',
    raw_author TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(platform, raw_author)
);
CREATE INDEX IF NOT EXISTS ix_aliases_author ON artist_aliases(raw_author, platform);
"""

SCHEMA_V3 = """
CREATE TABLE IF NOT EXISTS asset_classifications (
    asset_id INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    visual_category TEXT NOT NULL,
    dataset_relevance TEXT NOT NULL,
    confidence REAL,
    source TEXT,
    reason TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_class_vis ON asset_classifications(visual_category, dataset_relevance);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id TEXT PRIMARY KEY,
    preset TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS asset_stage_state (
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    stage_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    params_hash TEXT NOT NULL DEFAULT '',
    output_path TEXT,
    meta_json TEXT,
    error TEXT,
    retries INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (asset_id, stage_id)
);
CREATE INDEX IF NOT EXISTS ix_stage_status ON asset_stage_state(stage_id, status);
"""

SCHEMA_V4 = """
CREATE TABLE IF NOT EXISTS asset_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    version_sha256 TEXT NOT NULL,
    parent_sha256 TEXT,
    transform_kind TEXT NOT NULL, -- original | smart_crop | watermark_inpaint | rollback
    file_path TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    size_bytes INTEGER,
    params_json TEXT NOT NULL DEFAULT '{}',
    approved_by TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    UNIQUE(asset_id, version_sha256)
);
CREATE INDEX IF NOT EXISTS ix_asset_versions_active ON asset_versions(asset_id, is_active);

INSERT OR IGNORE INTO asset_versions(
    asset_id, version_sha256, parent_sha256, transform_kind, file_path,
    width, height, size_bytes, params_json, approved_by, is_active, created_at
)
SELECT
    a.id, a.sha256, NULL, 'original', a.path,
    a.width, a.height, a.size_bytes, '{}', 'ingest', 1, a.created_at
FROM assets a;

CREATE TABLE IF NOT EXISTS vision_run_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    asset_sha256 TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL DEFAULT 'v1',
    latency_ms REAL,
    raw_scores_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_evidence_asset_sha ON vision_run_evidence(asset_id, asset_sha256);

CREATE TABLE IF NOT EXISTS multimodal_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    asset_sha256 TEXT NOT NULL,
    pipeline_version TEXT NOT NULL DEFAULT 'multimodal-dag-v1',
    dataset_profile TEXT NOT NULL DEFAULT 'illustration_2d',
    container_type TEXT NOT NULL,
    primary_content TEXT NOT NULL,
    decision TEXT NOT NULL, -- relevant | recoverable_by_crop | potentially_relevant | not_relevant | uncertain
    abstention INTEGER NOT NULL DEFAULT 0,
    review_reason TEXT,
    axes_json TEXT NOT NULL,
    evidence_trail_json TEXT NOT NULL DEFAULT '[]',
    unresolved_divergences_json TEXT NOT NULL DEFAULT '[]',
    is_current INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_mm_current ON multimodal_decisions(asset_id, is_current, decision);

CREATE TABLE IF NOT EXISTS region_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    asset_sha256 TEXT NOT NULL,
    kind TEXT NOT NULL, -- ocr_text | watermark | ui_frame | smart_crop_proposal | irl_object | face
    bbox_or_poly_json TEXT NOT NULL,
    score REAL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    source_model TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_region_asset_sha ON region_annotations(asset_id, asset_sha256, kind);

CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    asset_sha256 TEXT NOT NULL,
    kind TEXT NOT NULL, -- abstention | smart_crop_approval | model_conflict | watermark_qa
    status TEXT NOT NULL DEFAULT 'pending', -- pending | approved | rejected | kept_original | superseded
    priority INTEGER NOT NULL DEFAULT 50,
    reason TEXT NOT NULL,
    proposal_json TEXT NOT NULL DEFAULT '{}',
    resolution_json TEXT,
    resolved_by TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_review_status ON review_queue(status, kind);

CREATE TABLE IF NOT EXISTS eval_ground_truth (
    cluster_id TEXT PRIMARY KEY,
    canonical_key TEXT NOT NULL,
    split TEXT NOT NULL, -- calibration | blind_holdout
    stratum TEXT NOT NULL,
    stratum_weight REAL NOT NULL DEFAULT 1.0,
    container_type TEXT,
    content_types_json TEXT,
    techniques_json TEXT,
    relevance_illustration_2d TEXT,
    annotator TEXT,
    notes TEXT,
    labeled_at TEXT
);
"""

SCHEMA_V5 = """
ALTER TABLE seen_assets ADD COLUMN phash TEXT;
ALTER TABLE seen_assets ADD COLUMN dhash TEXT;
ALTER TABLE seen_assets ADD COLUMN discarded_reason TEXT;
ALTER TABLE seen_assets ADD COLUMN discarded_category TEXT;
ALTER TABLE seen_assets ADD COLUMN retention_policy TEXT;
ALTER TABLE seen_assets ADD COLUMN purged_at TEXT;

CREATE INDEX IF NOT EXISTS ix_seen_status ON seen_assets(status);
CREATE INDEX IF NOT EXISTS ix_seen_phash ON seen_assets(phash);

CREATE TABLE IF NOT EXISTS retention_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER,
    sha256 TEXT NOT NULL,
    phash TEXT,
    dhash TEXT,
    action TEXT NOT NULL, -- purged_tombstone | skipped_on_reingest | restored
    category TEXT,
    reason TEXT,
    policy_name TEXT,
    actor TEXT NOT NULL DEFAULT 'system',
    created_at TEXT NOT NULL
);
"""

MIGRATIONS = [SCHEMA_V1, SCHEMA_V2, SCHEMA_V3, SCHEMA_V4, SCHEMA_V5]

SCHEMA_V6 = """
CREATE INDEX IF NOT EXISTS ix_assets_status_id ON assets(status, id DESC);
CREATE INDEX IF NOT EXISTS ix_assets_status_media_dims ON assets(status, media_type, width, height);
CREATE INDEX IF NOT EXISTS ix_origins_asset_id ON asset_origins(asset_id, id);
"""

SCHEMA_V7 = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    resource_class TEXT NOT NULL,      -- io | cpu | gpu | external
    status TEXT NOT NULL,              -- queued | running | completed | failed | cancelled | interrupted
    priority INTEGER NOT NULL DEFAULT 50,
    source TEXT NOT NULL DEFAULT 'ui', -- ui | rest | mcp | cli | system
    actor TEXT NOT NULL DEFAULT 'user',
    idempotency_key TEXT,
    progress REAL NOT NULL DEFAULT 0.0,
    stage TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT,
    error TEXT,
    pid INTEGER,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_tasks_status_class ON tasks(status, resource_class, priority, created_at);
CREATE INDEX IF NOT EXISTS ix_tasks_idem ON tasks(idempotency_key, status);

CREATE TABLE IF NOT EXISTS gpu_leases (
    lease_id TEXT PRIMARY KEY,
    device TEXT NOT NULL DEFAULT 'cuda:0',
    owner_task_id TEXT,
    owner_kind TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'ui',
    pid INTEGER NOT NULL,
    vram_mb INTEGER NOT NULL DEFAULT 0,
    exclusive INTEGER NOT NULL DEFAULT 0,
    priority INTEGER NOT NULL DEFAULT 50,
    status TEXT NOT NULL DEFAULT 'active', -- active | released | expired
    acquired_at TEXT NOT NULL,
    heartbeat_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    released_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_gpu_leases_active ON gpu_leases(device, status, expires_at);
"""

MIGRATIONS.append(SCHEMA_V6)
MIGRATIONS.append(SCHEMA_V7)


class Database:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._journal_mode = self._probe_journal_mode()
        self.migrate()

    def _probe_journal_mode(self) -> str:
        conn = sqlite3.connect(self.path, timeout=2, check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return "WAL"
        except sqlite3.OperationalError:
            return "DELETE"
        finally:
            conn.close()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            try:
                conn.execute(f"PRAGMA journal_mode={self._journal_mode}")
            except sqlite3.OperationalError:
                if self._journal_mode == "WAL":
                    self._journal_mode = "DELETE"
                    conn.execute("PRAGMA journal_mode=DELETE")
                else:
                    raise
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=60000")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=-32000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def migrate(self) -> None:
        with self._lock, self.connect() as c:
            version = c.execute("PRAGMA user_version").fetchone()[0]
            for i, script in enumerate(MIGRATIONS[version:], start=version + 1):
                c.executescript(script)
                c.execute(f"PRAGMA user_version={i}")

    # Helpers --------------------------------------------------------------
    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, tuple(params)).fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params: Iterable[Any] = ()) -> int:
        with self._lock, self.connect() as c:
            cur = c.execute(sql, tuple(params))
            return int(cur.lastrowid or cur.rowcount or 0)

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self._lock, self.connect() as c:
            c.executemany(sql, [tuple(r) for r in rows])


def jload(value: str | None, default: Any = None) -> Any:
    if not value:
        return default if default is not None else {}
    try:
        return json.loads(value)
    except Exception:
        return default if default is not None else {}


def jdump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
