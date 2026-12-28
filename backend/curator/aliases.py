"""Virtual artist tree & alias manager.

Physical folders on disk (`workspace/library/raw/<platform>/<author>/`) and
`asset_origins.author` remain untouched, while `artist_entities` + `artist_aliases`
let the UI and API group multiple accounts, platforms, or partitioned folders
under a single virtual artist node.
"""
from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any

from .db import Database, now_iso

_SUFFIX_NOISE_RE = re.compile(
    r"([_-](?:art|nsfw|sfw|alt|backup|main|acc|account|part\d+|subset\d+|shard\d+|v\d+)|\d+)$",
    re.I,
)


def _norm_author_key(name: str) -> str:
    s = name.strip().lstrip("@").lower()
    prev = None
    while prev != s:
        prev = s
        s = _SUFFIX_NOISE_RE.sub("", s)
    return re.sub(r"[^a-z0-9]", "", s)


class AliasManager:
    def __init__(self, db: Database):
        self.db = db

    def list_entities(self) -> list[dict[str, Any]]:
        entities = self.db.query("SELECT * FROM artist_entities ORDER BY canonical_name ASC")
        aliases = self.db.query("SELECT * FROM artist_aliases ORDER BY raw_author ASC")
        by_ent: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for al in aliases:
            by_ent[int(al["entity_id"])].append(al)

        out: list[dict[str, Any]] = []
        for ent in entities:
            eid = int(ent["id"])
            ent_aliases = by_ent.get(eid, [])
            raw_names = [a["raw_author"] for a in ent_aliases]
            asset_count = 0
            if raw_names:
                ph = ",".join("?" for _ in raw_names)
                row = self.db.one(
                    f"""
                    SELECT COUNT(DISTINCT a.id) AS n
                    FROM assets a
                    JOIN asset_origins ao ON ao.asset_id = a.id
                    WHERE a.status = 'active' AND ao.author IN ({ph})
                    """,
                    raw_names,
                )
                asset_count = int((row or {}).get("n") or 0)
            out.append({
                **ent,
                "aliases": ent_aliases,
                "asset_count": asset_count,
            })
        return out

    def alias_map(self) -> dict[tuple[str, str], str]:
        """Return {(platform, raw_author): canonical_name} lookup."""
        rows = self.db.query(
            """
            SELECT al.platform, al.raw_author, ae.canonical_name
            FROM artist_aliases al
            JOIN artist_entities ae ON ae.id = al.entity_id
            """
        )
        return {(str(r["platform"]), str(r["raw_author"])): str(r["canonical_name"]) for r in rows}

    def resolve_canonical(self, raw_author: str | None, platform: str | None = None) -> str | None:
        if not raw_author:
            return raw_author
        if platform:
            row = self.db.one(
                """
                SELECT ae.canonical_name
                FROM artist_aliases al
                JOIN artist_entities ae ON ae.id = al.entity_id
                WHERE al.raw_author = ? AND (al.platform = ? OR al.platform = '*')
                ORDER BY CASE WHEN al.platform = ? THEN 0 ELSE 1 END
                LIMIT 1
                """,
                (raw_author, platform, platform),
            )
        else:
            row = self.db.one(
                """
                SELECT ae.canonical_name
                FROM artist_aliases al
                JOIN artist_entities ae ON ae.id = al.entity_id
                WHERE al.raw_author = ?
                LIMIT 1
                """,
                (raw_author,),
            )
        return str(row["canonical_name"]) if row else raw_author

    def resolve_author_group(self, query_name: str) -> list[str]:
        """Expand a canonical_name or raw_author into all raw_authors in the same tree."""
        q = query_name.strip()
        if not q:
            return []
        ent = self.db.one("SELECT id, canonical_name FROM artist_entities WHERE canonical_name = ?", (q,))
        if not ent:
            ent = self.db.one(
                """
                SELECT ae.id, ae.canonical_name
                FROM artist_aliases al
                JOIN artist_entities ae ON ae.id = al.entity_id
                WHERE al.raw_author = ?
                LIMIT 1
                """,
                (q,),
            )
        if not ent:
            return [q]
        rows = self.db.query("SELECT raw_author FROM artist_aliases WHERE entity_id = ?", (int(ent["id"]),))
        names = {str(r["raw_author"]) for r in rows}
        names.add(str(ent["canonical_name"]))
        return sorted(names)

    def upsert_entity(
        self,
        *,
        canonical_name: str,
        aliases: list[dict[str, str]],
        notes: str = "",
    ) -> dict[str, Any]:
        cname = canonical_name.strip()
        if not cname:
            raise ValueError("canonical_name cannot be empty")
        now = now_iso()
        ent = self.db.one("SELECT id FROM artist_entities WHERE canonical_name = ?", (cname,))
        if ent:
            eid = int(ent["id"])
            self.db.execute(
                "UPDATE artist_entities SET notes=?, updated_at=? WHERE id=?",
                (notes.strip(), now, eid),
            )
        else:
            eid = self.db.execute(
                "INSERT INTO artist_entities(canonical_name, notes, created_at, updated_at) VALUES (?,?,?,?)",
                (cname, notes.strip(), now, now),
            )

        # Always ensure canonical_name itself is an alias if not already mapped
        for item in [{"platform": "*", "raw_author": cname}, *aliases]:
            raw_a = str(item.get("raw_author") or "").strip()
            plat = str(item.get("platform") or "*").strip() or "*"
            if not raw_a:
                continue
            self.db.execute(
                """
                INSERT INTO artist_aliases(entity_id, platform, raw_author, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(platform, raw_author) DO UPDATE SET entity_id=excluded.entity_id
                """,
                (eid, plat, raw_a, now),
            )

        return next(e for e in self.list_entities() if int(e["id"]) == eid)

    def delete_alias(self, alias_id: int) -> None:
        self.db.execute("DELETE FROM artist_aliases WHERE id=?", (int(alias_id),))

    def delete_entity(self, entity_id: int) -> None:
        self.db.execute("DELETE FROM artist_entities WHERE id=?", (int(entity_id),))

    def suggest_aliases(self) -> list[dict[str, Any]]:
        """Suggest candidate artist merges via name similarity & shared-asset overlap."""
        rows = self.db.query(
            """
            SELECT ao.platform, ao.author, COUNT(DISTINCT a.id) AS count
            FROM asset_origins ao
            JOIN assets a ON a.id = ao.asset_id
            WHERE a.status = 'active' AND ao.author IS NOT NULL AND ao.author != '' AND ao.author != 'unknown'
            GROUP BY ao.platform, ao.author
            ORDER BY count DESC
            """
        )
        existing_map = self.alias_map()

        def _is_mapped(plat: str, auth: str) -> bool:
            return (plat, auth) in existing_map or ("*", auth) in existing_map

        suggestions: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()

        # 1. Cross-account / cross-platform shared SHA256 assets
        shared = self.db.query(
            """
            SELECT ao1.author AS a1, ao1.platform AS p1, ao2.author AS a2, ao2.platform AS p2,
                   COUNT(DISTINCT ao1.asset_id) AS shared_count
            FROM asset_origins ao1
            JOIN asset_origins ao2 ON ao1.asset_id = ao2.asset_id AND ao1.author < ao2.author
            WHERE ao1.author IS NOT NULL AND ao2.author IS NOT NULL
              AND ao1.author != 'unknown' AND ao2.author != 'unknown'
            GROUP BY ao1.author, ao1.platform, ao2.author, ao2.platform
            HAVING shared_count >= 1
            ORDER BY shared_count DESC
            LIMIT 40
            """
        )
        for s in shared:
            a1, a2 = str(s["a1"]), str(s["a2"])
            if _is_mapped(str(s["p1"]), a1) and _is_mapped(str(s["p2"]), a2):
                continue
            pair = (min(a1, a2), max(a1, a2))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            suggestions.append({
                "canonical_suggestion": a1,
                "members": [
                    {"platform": str(s["p1"]), "raw_author": a1},
                    {"platform": str(s["p2"]), "raw_author": a2},
                ],
                "reason": f"{s['shared_count']} shared image(s) (identical SHA-256)",
                "confidence": 0.98,
            })

        # 2. Normalized name similarity (e.g. Luckyonn / luckyonn_alt / Luckyonn_part1)
        by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            auth = str(r["author"])
            key = _norm_author_key(auth)
            if len(key) >= 4:
                by_norm[key].append(r)

        for key, group in by_norm.items():
            distinct_authors = sorted({str(g["author"]) for g in group})
            if len(distinct_authors) < 2:
                continue
            canonical = max(group, key=lambda x: int(x["count"]))["author"]
            pair = (distinct_authors[0], distinct_authors[1])
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            suggestions.append({
                "canonical_suggestion": str(canonical),
                "members": [{"platform": str(g["platform"]), "raw_author": str(g["author"])} for g in group],
                "reason": f"Similar normalized handle ('{key}')",
                "confidence": 0.88,
            })

        # 3. Fuzzy string similarity among top authors
        top = rows[:60]
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a1, a2 = str(top[i]["author"]), str(top[j]["author"])
                if a1 == a2:
                    continue
                pair = (min(a1, a2), max(a1, a2))
                if pair in seen_pairs:
                    continue
                ratio = SequenceMatcher(None, a1.lower(), a2.lower()).ratio()
                if ratio >= 0.82:
                    seen_pairs.add(pair)
                    canonical = a1 if int(top[i]["count"]) >= int(top[j]["count"]) else a2
                    suggestions.append({
                        "canonical_suggestion": canonical,
                        "members": [
                            {"platform": str(top[i]["platform"]), "raw_author": a1},
                            {"platform": str(top[j]["platform"]), "raw_author": a2},
                        ],
                        "reason": f"Name similarity ({int(ratio * 100)}%)",
                        "confidence": round(ratio, 2),
                    })

        suggestions.sort(key=lambda x: float(x["confidence"]), reverse=True)
        return suggestions[:40]
