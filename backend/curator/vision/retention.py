"""Selective Long-Term Retention & Tombstone Deduplication (Memes & Low-Value Artifacts).

Allows removing low-utility files (such as discarded memes or old slop) from active disk
storage after a user-configured evaluation window or explicit approval, while preserving
their cryptographic (`sha256`) and perceptual (`phash`, `dhash`) fingerprints + minimal
provenance in `seen_assets` and `retention_audit_log`.

Future crawls recognize matching or perceptually similar (`Hamming <= threshold`) memes
without re-storing the physical file. Deletion always requires explicit policy/user permission.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import Settings
from ..db import Database, now_iso


def compute_image_fingerprints(path: Path) -> tuple[str | None, str | None]:
    """Compute perceptual pHash and dHash strings for long-term tombstone matching."""
    import imagehash

    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return str(imagehash.phash(rgb)), str(imagehash.dhash(rgb))
    except Exception:
        return None, None


def _hamming_hex(h1: str, h2: str) -> int:
    import imagehash

    return int(imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2))


class RetentionManager:
    def __init__(self, db: Database, settings: Settings | None = None):
        self.db = db
        self.settings = settings

    def get_policy(self) -> dict[str, Any]:
        if self.settings:
            return dict(self.settings.get("curation.retention", {}) or {})
        return {
            "enabled": False,
            "meme_retention_days": 30,
            "discard_phash_max_dist": 6,
            "allow_delete": False,
        }

    def purge_to_tombstone(
        self,
        asset_ids: list[int],
        *,
        category: str = "meme",
        reason: str = "selective_retention_purge",
        policy_name: str = "manual",
        allow_delete: bool = False,
        actor: str = "user",
    ) -> dict[str, Any]:
        """Remove physical files for selected low-value assets while keeping hashes in `seen_assets`."""
        pol = self.get_policy()
        if not (allow_delete or pol.get("allow_delete", False)):
            raise PermissionError(
                "Physical deletion is disabled by retention policy (`curation.retention.allow_delete=False`). "
                "Pass allow_delete=True explicitly or enable deletion permission in settings."
            )

        now = now_iso()
        purged: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for aid in asset_ids:
            row = self.db.one(
                """
                SELECT a.id, a.sha256, a.path, a.subset_name,
                       (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
                       (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author,
                       (SELECT ao.post_id FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS post_id,
                       (SELECT ao.post_url FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS post_url,
                       (SELECT ao.source_url FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS source_url
                FROM assets a WHERE a.id=?
                """,
                (int(aid),),
            )
            if not row:
                errors.append({"asset_id": aid, "error": "Asset not found"})
                continue

            fpath = Path(str(row["path"]))
            phash, dhash = compute_image_fingerprints(fpath) if fpath.is_file() else (None, None)

            if fpath.is_file():
                fpath.unlink(missing_ok=True)
            for ext in (".txt", ".json"):
                sc = fpath.with_suffix(ext)
                if sc.is_file():
                    sc.unlink(missing_ok=True)

            sha = str(row["sha256"])
            self.db.execute("UPDATE assets SET status='purged_tombstone' WHERE id=?", (int(aid),))
            self.db.execute(
                """
                INSERT INTO seen_assets(
                    sha256, platform, author, post_id, post_url, source_url,
                    status, subset_name, last_path, phash, dhash,
                    discarded_reason, discarded_category, retention_policy, purged_at,
                    first_seen_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'purged_tombstone', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha256) DO UPDATE SET
                  status='purged_tombstone',
                  phash=COALESCE(excluded.phash, seen_assets.phash),
                  dhash=COALESCE(excluded.dhash, seen_assets.dhash),
                  discarded_reason=excluded.discarded_reason,
                  discarded_category=excluded.discarded_category,
                  retention_policy=excluded.retention_policy,
                  purged_at=excluded.purged_at,
                  updated_at=excluded.updated_at
                """,
                (
                    sha,
                    row.get("platform"),
                    row.get("author"),
                    row.get("post_id"),
                    row.get("post_url"),
                    row.get("source_url"),
                    row.get("subset_name"),
                    str(fpath),
                    phash,
                    dhash,
                    reason,
                    category,
                    policy_name,
                    now,
                    now,
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO retention_audit_log(
                    asset_id, sha256, phash, dhash, action, category, reason, policy_name, actor, created_at
                ) VALUES (?, ?, ?, ?, 'purged_tombstone', ?, ?, ?, ?, ?)
                """,
                (int(aid), sha, phash, dhash, category, reason, policy_name, actor, now),
            )
            purged.append({"asset_id": int(aid), "sha256": sha, "phash": phash, "dhash": dhash})

        return {
            "ok": True,
            "purged_count": len(purged),
            "error_count": len(errors),
            "purged": purged,
            "errors": errors,
        }

    def purge_expired_discarded(
        self,
        *,
        category: str = "Meme",
        retention_days: int | None = None,
        allow_delete: bool = False,
        actor: str = "retention_scheduler",
    ) -> dict[str, Any]:
        """Purge discarded/non-relevant items (e.g. Memes) older than `retention_days`."""
        pol = self.get_policy()
        days = int(retention_days if retention_days is not None else pol.get("meme_retention_days", 30))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(0, days))).isoformat(timespec="seconds")
        rows = self.db.query(
            """
            SELECT a.id
            FROM assets a
            JOIN asset_classifications ac ON ac.asset_id = a.id
            WHERE a.status IN ('active', 'quarantined')
              AND ac.dataset_relevance = 'Não relevante'
              AND ac.visual_category = ?
              AND a.created_at <= ?
            """,
            (category, cutoff),
        )
        ids = [int(r["id"]) for r in rows]
        if not ids:
            return {"ok": True, "purged_count": 0, "error_count": 0, "purged": [], "errors": []}
        return self.purge_to_tombstone(
            ids,
            category=category,
            reason=f"expired_after_{days}_days",
            policy_name=f"auto_{category.lower()}_{days}d",
            allow_delete=allow_delete,
            actor=actor,
        )

    def check_discarded_match(
        self,
        *,
        sha256: str,
        image_path: Path | None = None,
        phash_max_dist: int | None = None,
    ) -> dict[str, Any] | None:
        """Recognize previously discarded/purged memes via exact SHA-256 or perceptual pHash."""
        exact = self.db.one(
            "SELECT sha256, status, discarded_category, discarded_reason, phash FROM seen_assets "
            "WHERE sha256=? AND status IN ('deleted', 'quarantined', 'purged_tombstone')",
            (sha256,),
        )
        if exact:
            return {"match_type": "exact_sha256", "dist": 0, **exact}

        if image_path is None or not image_path.is_file():
            return None
        max_dist = int(phash_max_dist if phash_max_dist is not None else self.get_policy().get("discard_phash_max_dist", 6))
        if max_dist < 0:
            return None

        ph, _dh = compute_image_fingerprints(image_path)
        if not ph:
            return None

        candidates = self.db.query(
            "SELECT sha256, status, discarded_category, discarded_reason, phash FROM seen_assets "
            "WHERE phash IS NOT NULL AND status IN ('deleted', 'quarantined', 'purged_tombstone')"
        )
        for cand in candidates:
            cph = cand.get("phash")
            if not cph:
                continue
            try:
                dist = _hamming_hex(ph, str(cph))
            except Exception:
                continue
            if dist <= max_dist:
                return {"match_type": "perceptual_phash", "dist": dist, **cand}
        return None
