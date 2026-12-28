"""Ingestão de arquivos coletados na biblioteca, deduplicação exata por SHA-256,
geração de miniaturas WebP e atualização de estado/subsets.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .db import Database, jdump, now_iso
from .events import EventBus
from .image_optimizer import optimize_image_file
from .vision.retention import RetentionManager
from .workspace import Workspace

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif", ".avif", ".jfif"}
VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"}
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS

SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_segment(val: str | None, fallback: str = "unknown") -> str:
    cleaned = SAFE_RE.sub("_", (val or "").strip()).strip("._-")
    return cleaned[:80] if cleaned else fallback


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def media_type_for(ext: str) -> str | None:
    e = ext.lower()
    if e in IMAGE_EXTS:
        return "image"
    if e in VIDEO_EXTS:
        return "video"
    if e in AUDIO_EXTS:
        return "audio"
    return None


def _extract_meta_fields(meta: dict[str, Any], default_platform: str) -> dict[str, str | None]:
    """Extrai campos padronizados de sidecars variados (gallery-dl X, Instagram, Reddit, Pawchive, Boorus)."""
    raw_user = meta.get("user")
    user_str = raw_user.get("name") if isinstance(raw_user, dict) else (str(raw_user) if raw_user else None)
    author = (
        (meta.get("author") or {}).get("name") if isinstance(meta.get("author"), dict) else meta.get("author")
    ) or (
        meta.get("username")
    ) or (
        user_str if (user_str and not user_str.isdigit()) else None
    ) or meta.get("uploader") or meta.get("artist") or meta.get("owner") or user_str
    if isinstance(author, list):
        author = ", ".join(str(x) for x in author if x)

    post_id = (
        meta.get("tweet_id") or meta.get("post_id") or meta.get("shortcode")
        or meta.get("id") or meta.get("submission_id")
    )
    post_url = meta.get("post_url") or meta.get("webpage_url") or meta.get("permalink")
    if not post_url and default_platform == "x" and author and post_id:
        post_url = f"https://x.com/{author}/status/{post_id}"
    elif not post_url and default_platform == "instagram" and meta.get("shortcode"):
        post_url = f"https://www.instagram.com/p/{meta['shortcode']}/"

    text = (
        meta.get("content") or meta.get("description") or meta.get("title")
        or meta.get("caption") or meta.get("body") or ""
    )
    if isinstance(text, list):
        text = "\n".join(str(x) for x in text)

    tags_raw = meta.get("tags") or meta.get("hashtags") or meta.get("tag_string") or ""
    if isinstance(tags_raw, dict):
        flat: list[str] = []
        for vals in tags_raw.values():
            if isinstance(vals, list):
                flat.extend(str(v) for v in vals)
        tags = ", ".join(flat)
    elif isinstance(tags_raw, list):
        tags = ", ".join(str(v) for v in tags_raw)
    else:
        tags = str(tags_raw)

    posted_at = str(meta.get("date") or meta.get("created_at") or meta.get("post_date") or "") or None
    return {
        "author": str(author) if author else None,
        "post_id": str(post_id) if post_id else None,
        "post_url": str(post_url) if post_url else None,
        "posted_at": posted_at,
        "text": str(text)[:4000] if text else None,
        "tags": tags[:4000] if tags else None,
    }


def _find_sidecar_json(media_path: Path) -> Path | None:
    """gallery-dl --write-metadata gera `<arquivo>.<ext>.json` ou `<stem>.json`."""
    candidates = [
        Path(str(media_path) + ".json"),
        media_path.with_suffix(".json"),
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


class Ingestor:
    def __init__(self, ws: Workspace, db: Database, bus: EventBus, settings: Any = None):
        self.ws = ws
        self.db = db
        self.bus = bus
        self.retention = RetentionManager(db, settings)

    def thumb_path(self, sha256: str) -> Path:
        d = self.ws.p("cache", "thumbs", sha256[:2])
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{sha256}.webp"

    def _probe_and_thumb(self, path: Path, mtype: str, sha: str) -> tuple[int | None, int | None]:
        if mtype != "image":
            return None, None
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            tpath = self.thumb_path(sha)
            if not tpath.exists():
                thumb = im.copy()
                thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
                if thumb.mode not in ("RGB", "RGBA"):
                    thumb = thumb.convert("RGBA" if "A" in thumb.getbands() else "RGB")
                thumb.save(tpath, "WEBP", quality=82)
            return w, h

    def ingest_staging_dir(
        self,
        staging_dir: Path,
        *,
        platform: str,
        source_url: str,
        job_id: str | None = None,
        item_id: int | None = None,
        fallback_author: str | None = None,
        image_options: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        """Move mídias válidas de `staging_dir` para `library/raw/<platform>/<author>/`
        e arquivos ainda não classificados como imagem/vídeo/áudio (ex.: .psd, .zip, .clip, .pdf)
        para `library/raw/<platform>/<author>/sandbox/`.
        Registra `assets` + `asset_origins`; duplicatas exatas (mesmo SHA-256) não duplicam o arquivo.
        """
        stats = {
            "new_assets": 0,
            "duplicate_assets": 0,
            "sandbox_files": 0,
            "origins": 0,
            "corrupt": 0,
            "optimized": 0,
            "saved_bytes": 0,
        }
        if not staging_dir.exists():
            return stats

        all_files = sorted(p for p in staging_dir.rglob("*") if p.is_file())
        # Identifica sidecars (.json / .txt associados a outro arquivo) para não ingeri-los como arquivos soltos
        sidecar_paths: set[Path] = set()
        for p in all_files:
            if p.suffix.lower() in (".json", ".txt"):
                continue
            sc = _find_sidecar_json(p)
            if sc:
                sidecar_paths.add(sc)
            tx = p.with_suffix(".txt")
            if tx.exists():
                sidecar_paths.add(tx)

        files = [p for p in all_files if p not in sidecar_paths and not p.name.endswith(".json")]
        for src in files:
            sidecar = _find_sidecar_json(src)
            txt_sidecar = src.with_suffix(".txt") if src.with_suffix(".txt").exists() else None
            if image_options and image_options.get("enabled"):
                opt = optimize_image_file(src, image_options)
                if opt.changed:
                    src = opt.path
                    stats["optimized"] += 1
                    stats["saved_bytes"] += max(0, opt.orig_bytes - opt.new_bytes)

            mtype = media_type_for(src.suffix) or "sandbox"
            is_sandbox = mtype == "sandbox"
            meta: dict[str, Any] = {}
            if sidecar:
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    meta = {}
            fields = _extract_meta_fields(meta, platform)
            if not fields["tags"] and txt_sidecar:
                fields["tags"] = txt_sidecar.read_text(encoding="utf-8", errors="replace").strip()[:4000]

            author = fields["author"] or fallback_author or "unknown"
            sha = sha256_file(src)
            w: int | None = None
            h: int | None = None
            if not is_sandbox:
                try:
                    w, h = self._probe_and_thumb(src, mtype, sha)
                except Exception:
                    stats["corrupt"] += 1
                    continue

            existing = self.db.one("SELECT id, path, status FROM assets WHERE sha256=?", (sha,))
            seen_match = None
            if not existing:
                seen_match = self.retention.check_discarded_match(
                    sha256=sha,
                    image_path=src if not is_sandbox else None,
                )
            author_dir = self.ws.library / "raw" / safe_segment(platform) / safe_segment(author)
            dest_dir = (author_dir / "sandbox") if is_sandbox else author_dir
            dest_dir.mkdir(parents=True, exist_ok=True)

            if not existing and seen_match:
                # Previously deleted, quarantined as slop, or purged_tombstone (exact SHA-256 or pHash match):
                # recognize without re-storing the physical file.
                self.db.execute(
                    """
                    INSERT INTO retention_audit_log(
                        asset_id, sha256, phash, action, category, reason, policy_name, actor, created_at
                    ) VALUES (NULL, ?, ?, 'skipped_on_reingest', ?, ?, ?, 'ingestor', ?)
                    """,
                    (
                        sha,
                        seen_match.get("phash"),
                        seen_match.get("discarded_category"),
                        f"{seen_match.get('match_type')}(dist={seen_match.get('dist')})",
                        seen_match.get("status"),
                        now_iso(),
                    ),
                )
                stats["duplicate_assets"] += 1
                src.unlink(missing_ok=True)
                if sidecar and sidecar.exists():
                    sidecar.unlink(missing_ok=True)
                if txt_sidecar and txt_sidecar.exists():
                    txt_sidecar.unlink(missing_ok=True)
                continue

            if existing:
                asset_id = int(existing["id"])
                canonical_path = Path(existing["path"])
                stats["duplicate_assets"] += 1
                src.unlink(missing_ok=True)
                if existing.get("status") in ("deleted", "quarantined"):
                    if sidecar and sidecar.exists():
                        sidecar.unlink(missing_ok=True)
                    if txt_sidecar and txt_sidecar.exists():
                        txt_sidecar.unlink(missing_ok=True)
                    continue
            else:
                dest_name = f"{sha[:12]}_{safe_segment(src.stem, 'file')}{src.suffix.lower()}"
                canonical_path = dest_dir / dest_name
                if not canonical_path.exists():
                    shutil.move(str(src), str(canonical_path))
                else:
                    src.unlink(missing_ok=True)
                size_bytes = canonical_path.stat().st_size
                asset_status = "sandbox" if is_sandbox else "active"
                now = now_iso()
                asset_id = self.db.execute(
                    """
                    INSERT INTO assets(sha256, path, media_type, ext, size_bytes, width, height, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sha, str(canonical_path), mtype, canonical_path.suffix.lower(), size_bytes, w, h, asset_status, now),
                )
                self.db.execute(
                    """
                    INSERT OR REPLACE INTO seen_assets(
                        sha256, platform, author, post_id, post_url, source_url, status, subset_name, last_path, first_seen_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, COALESCE((SELECT first_seen_at FROM seen_assets WHERE sha256=?), ?), ?)
                    """,
                    (sha, platform, author, fields["post_id"], fields["post_url"], source_url, asset_status, str(canonical_path), sha, now, now),
                )
                if is_sandbox:
                    stats["sandbox_files"] += 1
                else:
                    stats["new_assets"] += 1

            meta_dest: Path | None = None
            if sidecar and sidecar.exists():
                meta_dir = author_dir / "_meta"
                meta_dir.mkdir(parents=True, exist_ok=True)
                meta_dest = meta_dir / f"{sha[:12]}_{safe_segment(sidecar.stem)}.json"
                if not meta_dest.exists():
                    shutil.move(str(sidecar), str(meta_dest))
                else:
                    sidecar.unlink(missing_ok=True)
            if txt_sidecar and txt_sidecar.exists():
                txt_dest = canonical_path.with_suffix(".txt")
                if not txt_dest.exists():
                    shutil.move(str(txt_sidecar), str(txt_dest))
                else:
                    txt_sidecar.unlink(missing_ok=True)

            origin_file_key = str(meta_dest or canonical_path)
            self.db.execute(
                """
                INSERT OR IGNORE INTO asset_origins(
                    asset_id, platform, author, post_id, post_url, source_url,
                    posted_at, text, tags, file_path, metadata_path, job_id, item_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id, platform, author, fields["post_id"], fields["post_url"], source_url,
                    fields["posted_at"], fields["text"], fields["tags"], origin_file_key,
                    str(meta_dest) if meta_dest else None, job_id, item_id, now_iso(),
                ),
            )
            stats["origins"] += 1

        self.write_global_state()
        if stats["new_assets"] or stats["duplicate_assets"] or stats["sandbox_files"]:
            self.bus.publish("assets_ingested", {"platform": platform, "job_id": job_id, **stats})
        return stats

    def write_global_state(self) -> dict[str, Any]:
        """Atualiza `workspace/state/summary.json` com o estado global do conjunto."""
        total = (self.db.one("SELECT COUNT(*) AS n, COALESCE(SUM(size_bytes),0) AS sz FROM assets WHERE status='active'")
                 or {"n": 0, "sz": 0})
        by_platform = self.db.query(
            "SELECT platform, COUNT(DISTINCT asset_id) AS assets, COUNT(*) AS origins "
            "FROM asset_origins GROUP BY platform ORDER BY assets DESC"
        )
        summary = {
            "updated_at": now_iso(),
            "total_assets": total["n"],
            "total_bytes": total["sz"],
            "by_platform": by_platform,
        }
        state_file = self.ws.p("state", "summary.json")
        state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(jdump(summary), encoding="utf-8")
        os.replace(tmp, state_file)
        return summary

    def save_subset(self, name: str, asset_ids: list[int], description: str = "", filters: dict[str, Any] | None = None) -> dict[str, Any]:
        """Cria/atualiza um subset (manifesto em `workspace/subsets/<nome>/manifest.json`)."""
        slug = safe_segment(name, "subset")
        sub_dir = self.ws.p("subsets", slug)
        sub_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        if asset_ids:
            placeholders = ",".join("?" for _ in asset_ids)
            rows = self.db.query(
                f"SELECT id, sha256, path, media_type, width, height, size_bytes FROM assets WHERE id IN ({placeholders})",
                asset_ids,
            )
        manifest = {
            "name": name,
            "slug": slug,
            "description": description,
            "filters": filters or {},
            "count": len(rows),
            "updated_at": now_iso(),
            "assets": rows,
        }
        (sub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"slug": slug, "name": name, "count": len(rows), "path": str(sub_dir / "manifest.json")}

    def list_subsets(self) -> list[dict[str, Any]]:
        root = self.ws.p("subsets")
        out = []
        if not root.exists():
            return out
        for mf in sorted(root.glob("*/manifest.json")):
            try:
                d = json.loads(mf.read_text(encoding="utf-8"))
                out.append({
                    "slug": d.get("slug") or mf.parent.name,
                    "name": d.get("name") or mf.parent.name,
                    "description": d.get("description") or "",
                    "count": d.get("count", 0),
                    "updated_at": d.get("updated_at"),
                })
            except Exception:
                continue
        return out

    def is_source_seen(self, platform: str, *, post_id: str | None = None, post_url: str | None = None) -> bool:
        """Check whether a post_id or post_url was already seen (active, quarantined, deleted, or subsetted)."""
        if post_id:
            row = self.db.one(
                "SELECT 1 FROM seen_assets WHERE platform=? AND post_id=? LIMIT 1",
                (platform, str(post_id)),
            )
            if row:
                return True
        if post_url:
            row = self.db.one(
                "SELECT 1 FROM seen_assets WHERE platform=? AND post_url=? LIMIT 1",
                (platform, str(post_url)),
            )
            if row:
                return True
        return False

    def random_split_into_subsets(
        self,
        *,
        name_prefix: str,
        n_splits: int = 8,
        seed: int = 42,
        author: str | None = None,
        platform: str | None = None,
        asset_ids: list[int] | None = None,
        move_to_subfolders: bool = True,
    ) -> dict[str, Any]:
        """Randomly partition active assets into `n_splits` balanced subsets.

        When `move_to_subfolders=True`, moves each image + `.txt`/`.json` sidecars into
        `<author_dir>/subset_01..subset_NN/` while keeping `asset_origins.author` unchanged
        and updating `assets.path`, `assets.subset_name`, and `seen_assets`.
        """
        import random

        n_splits = max(2, min(64, int(n_splits)))
        wheres = ["a.status = 'active'"]
        params: list[Any] = []
        if asset_ids:
            ph = ",".join("?" for _ in asset_ids)
            wheres.append(f"a.id IN ({ph})")
            params.extend(int(x) for x in asset_ids)
        if platform:
            wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
            params.append(platform)
        if author:
            wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author=?)")
            params.append(author)

        rows = self.db.query(
            f"""
            SELECT a.id, a.sha256, a.path, a.media_type, a.width, a.height, a.size_bytes,
                   (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
                   (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author
            FROM assets a
            WHERE {' AND '.join(wheres)}
            ORDER BY a.id ASC
            """,
            params,
        )
        if not rows:
            raise ValueError("No active assets matched the split criteria.")

        rng = random.Random(int(seed))
        shuffled = list(rows)
        rng.shuffle(shuffled)

        chunks: list[list[dict[str, Any]]] = [[] for _ in range(n_splits)]
        for idx, r in enumerate(shuffled):
            chunks[idx % n_splits].append(r)

        created_subsets: list[dict[str, Any]] = []
        base_slug = safe_segment(name_prefix, "split")
        now = now_iso()

        for part_idx, chunk in enumerate(chunks, start=1):
            part_tag = f"subset_{part_idx:02d}"
            subset_name = f"{base_slug}_{part_tag}"
            part_ids: list[int] = []

            for r in chunk:
                aid = int(r["id"])
                src = Path(r["path"])
                new_path = src

                if move_to_subfolders and src.exists():
                    # Place inside <author_dir>/subset_XX/ (avoid nesting subset_XX/subset_YY)
                    parent = src.parent
                    if parent.name.startswith("subset_") and parent.name[7:].isdigit():
                        author_root = parent.parent
                    else:
                        author_root = parent
                    target_dir = author_root / part_tag
                    target_dir.mkdir(parents=True, exist_ok=True)
                    dst = target_dir / src.name
                    if dst != src:
                        if not dst.exists():
                            shutil.move(str(src), str(dst))
                        for ext in (".txt", ".json"):
                            sc = src.with_suffix(ext)
                            if sc.exists():
                                sc_dst = dst.with_suffix(ext)
                                if not sc_dst.exists():
                                    shutil.move(str(sc), str(sc_dst))
                        new_path = dst

                self.db.execute(
                    "UPDATE assets SET path=?, subset_name=? WHERE id=?",
                    (str(new_path), subset_name, aid),
                )
                self.db.execute(
                    "UPDATE seen_assets SET subset_name=?, last_path=?, updated_at=? WHERE sha256=?",
                    (subset_name, str(new_path), now, str(r["sha256"])),
                )
                if new_path != src:
                    self.db.execute(
                        "UPDATE asset_origins SET file_path=? WHERE asset_id=? AND file_path=?",
                        (str(new_path), aid, str(src)),
                    )
                part_ids.append(aid)

            info = self.save_subset(
                name=subset_name,
                asset_ids=part_ids,
                description=f"Random split {part_idx}/{n_splits} (seed={seed})",
                filters={"author": author, "platform": platform, "seed": seed, "part": part_idx, "n_splits": n_splits},
            )
            created_subsets.append(info)

        return {
            "ok": True,
            "total_assets": len(shuffled),
            "n_splits": n_splits,
            "seed": seed,
            "subsets": created_subsets,
        }
        for mf in sorted(root.glob("*/manifest.json")):
            try:
                d = json.loads(mf.read_text(encoding="utf-8"))
                out.append({
                    "slug": d.get("slug") or mf.parent.name,
                    "name": d.get("name") or mf.parent.name,
                    "description": d.get("description") or "",
                    "count": d.get("count", 0),
                    "updated_at": d.get("updated_at"),
                })
            except Exception:
                continue
        return out

    def is_source_seen(self, platform: str, *, post_id: str | None = None, post_url: str | None = None) -> bool:
        """Check whether a post_id or post_url was already seen (active, quarantined, deleted, or subsetted)."""
        if post_id:
            row = self.db.one(
                "SELECT 1 FROM seen_assets WHERE platform=? AND post_id=? LIMIT 1",
                (platform, str(post_id)),
            )
            if row:
                return True
        if post_url:
            row = self.db.one(
                "SELECT 1 FROM seen_assets WHERE platform=? AND post_url=? LIMIT 1",
                (platform, str(post_url)),
            )
            if row:
                return True
        return False

    def random_split_into_subsets(
        self,
        *,
        name_prefix: str,
        n_splits: int = 8,
        seed: int = 42,
        author: str | None = None,
        platform: str | None = None,
        asset_ids: list[int] | None = None,
        move_to_subfolders: bool = True,
    ) -> dict[str, Any]:
        """Randomly partition active assets into `n_splits` balanced subsets.

        When `move_to_subfolders=True`, moves each image + `.txt`/`.json` sidecars into
        `<author_dir>/subset_01..subset_NN/` while keeping `asset_origins.author` unchanged
        and updating `assets.path`, `assets.subset_name`, and `seen_assets`.
        """
        import random

        n_splits = max(2, min(64, int(n_splits)))
        wheres = ["a.status = 'active'"]
        params: list[Any] = []
        if asset_ids:
            ph = ",".join("?" for _ in asset_ids)
            wheres.append(f"a.id IN ({ph})")
            params.extend(int(x) for x in asset_ids)
        if platform:
            wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
            params.append(platform)
        if author:
            wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.author=?)")
            params.append(author)

        rows = self.db.query(
            f"""
            SELECT a.id, a.sha256, a.path, a.media_type, a.width, a.height, a.size_bytes,
                   (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
                   (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author
            FROM assets a
            WHERE {' AND '.join(wheres)}
            ORDER BY a.id ASC
            """,
            params,
        )
        if not rows:
            raise ValueError("No active assets matched the split criteria.")

        rng = random.Random(int(seed))
        shuffled = list(rows)
        rng.shuffle(shuffled)

        chunks: list[list[dict[str, Any]]] = [[] for _ in range(n_splits)]
        for idx, r in enumerate(shuffled):
            chunks[idx % n_splits].append(r)

        created_subsets: list[dict[str, Any]] = []
        base_slug = safe_segment(name_prefix, "split")
        now = now_iso()

        for part_idx, chunk in enumerate(chunks, start=1):
            part_tag = f"subset_{part_idx:02d}"
            subset_name = f"{base_slug}_{part_tag}"
            part_ids: list[int] = []

            for r in chunk:
                aid = int(r["id"])
                src = Path(r["path"])
                new_path = src

                if move_to_subfolders and src.exists():
                    # Place inside <author_dir>/subset_XX/ (avoid nesting subset_XX/subset_YY)
                    parent = src.parent
                    if parent.name.startswith("subset_") and parent.name[7:].isdigit():
                        author_root = parent.parent
                    else:
                        author_root = parent
                    target_dir = author_root / part_tag
                    target_dir.mkdir(parents=True, exist_ok=True)
                    dst = target_dir / src.name
                    if dst != src:
                        if not dst.exists():
                            shutil.move(str(src), str(dst))
                        for ext in (".txt", ".json"):
                            sc = src.with_suffix(ext)
                            if sc.exists():
                                sc_dst = dst.with_suffix(ext)
                                if not sc_dst.exists():
                                    shutil.move(str(sc), str(sc_dst))
                        new_path = dst

                self.db.execute(
                    "UPDATE assets SET path=?, subset_name=? WHERE id=?",
                    (str(new_path), subset_name, aid),
                )
                self.db.execute(
                    "UPDATE seen_assets SET subset_name=?, last_path=?, updated_at=? WHERE sha256=?",
                    (subset_name, str(new_path), now, str(r["sha256"])),
                )
                if new_path != src:
                    self.db.execute(
                        "UPDATE asset_origins SET file_path=? WHERE asset_id=? AND file_path=?",
                        (str(new_path), aid, str(src)),
                    )
                part_ids.append(aid)

            info = self.save_subset(
                name=subset_name,
                asset_ids=part_ids,
                description=f"Random split {part_idx}/{n_splits} (seed={seed})",
                filters={"author": author, "platform": platform, "seed": seed, "part": part_idx, "n_splits": n_splits},
            )
            created_subsets.append(info)

        return {
            "ok": True,
            "total_assets": len(shuffled),
            "n_splits": n_splits,
            "seed": seed,
            "subsets": created_subsets,
        }
