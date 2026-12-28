"""Dataset coverage analytics per Artist (respecting Alias Trees) and per Subset.

Provides actionable counts and percentages for both humans (Dashboard UI)
and agents (`GET /api/analytics/coverage`):
  - watermark_edited_count / watermark_edited_pct
  - slop_count / slop_pct (quarantined or classified as 'Não relevante')
  - tagged_count / tagged_pct (.txt caption present on disk or stage 'tagger' done)
  - needs_review_count / failed_count
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .aliases import AliasManager
from .db import Database


def compute_coverage(db: Database, aliases: AliasManager) -> dict[str, Any]:
    amap = aliases.alias_map()

    assets = db.query(
        """
        SELECT a.id, a.path, a.status, a.subset_name,
               (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
               (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author
        FROM assets a
        WHERE a.media_type = 'image' AND a.status IN ('active', 'quarantined')
        """
    )

    cls_rows = db.query("SELECT asset_id, visual_category, dataset_relevance FROM asset_classifications")
    cls_map = {int(r["asset_id"]): r for r in cls_rows}

    stage_rows = db.query("SELECT asset_id, stage_id, status FROM asset_stage_state")
    wm_done: set[int] = set()
    tag_done: set[int] = set()
    needs_review: set[int] = set()
    failed: set[int] = set()
    for sr in stage_rows:
        aid = int(sr["asset_id"])
        sid = str(sr["stage_id"])
        st = str(sr["status"])
        if sid == "watermark" and st == "done":
            wm_done.add(aid)
        if sid == "tagger" and st == "done":
            tag_done.add(aid)
        if st == "needs_review":
            needs_review.add(aid)
        elif st == "failed":
            failed.add(aid)

    def _new_bucket(label: str) -> dict[str, Any]:
        return {
            "name": label,
            "total": 0,
            "active": 0,
            "slop": 0,
            "watermark_edited": 0,
            "tagged": 0,
            "needs_review": 0,
            "failed": 0,
        }

    by_artist: dict[str, dict[str, Any]] = {}
    by_subset: dict[str, dict[str, Any]] = {}
    totals = _new_bucket("all")
    axis_counts: dict[str, int] = defaultdict(int)
    rel_counts: dict[str, int] = defaultdict(int)

    for a in assets:
        aid = int(a["id"])
        raw_auth = str(a.get("author") or "unknown")
        plat = str(a.get("platform") or "")
        disp_auth = amap.get((plat, raw_auth)) or amap.get(("*", raw_auth)) or raw_auth
        subset_name = str(a.get("subset_name") or "").strip()

        cinfo = cls_map.get(aid)
        if cinfo:
            axis_counts[str(cinfo["visual_category"])] += 1
            rel_counts[str(cinfo["dataset_relevance"])] += 1

        is_slop = (a["status"] == "quarantined") or (cinfo and cinfo["dataset_relevance"] == "Não relevante")
        is_wm = aid in wm_done
        p = Path(str(a["path"]))
        is_tagged = (aid in tag_done) or (a["status"] == "active" and p.with_suffix(".txt").is_file())
        is_rev = aid in needs_review
        is_fail = aid in failed

        buckets = [totals, by_artist.setdefault(disp_auth, _new_bucket(disp_auth))]
        if subset_name:
            buckets.append(by_subset.setdefault(subset_name, _new_bucket(subset_name)))

        for b in buckets:
            b["total"] += 1
            if a["status"] == "active":
                b["active"] += 1
            if is_slop:
                b["slop"] += 1
            if is_wm:
                b["watermark_edited"] += 1
            if is_tagged:
                b["tagged"] += 1
            if is_rev:
                b["needs_review"] += 1
            if is_fail:
                b["failed"] += 1

    def _finalize(b: dict[str, Any]) -> dict[str, Any]:
        tot = max(1, b["total"])
        act = max(1, b["active"])
        return {
            **b,
            "slop_pct": round(100.0 * b["slop"] / tot, 1),
            "watermark_edited_pct": round(100.0 * b["watermark_edited"] / act, 1),
            "tagged_pct": round(100.0 * b["tagged"] / act, 1),
        }

    artists_out = sorted([_finalize(v) for v in by_artist.values()], key=lambda x: x["total"], reverse=True)[:80]
    subsets_out = sorted([_finalize(v) for v in by_subset.values()], key=lambda x: x["name"])

    return {
        "summary": _finalize(totals),
        "visual_categories": dict(axis_counts),
        "dataset_relevances": dict(rel_counts),
        "by_artist": artists_out,
        "by_subset": subsets_out,
    }
