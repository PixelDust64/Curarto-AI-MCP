"""Phase 1: Anti-Leakage Equivalence Clustering & Stratified Human Ground Truth Protocol.

Prevents duplicate/variant data leakage between Calibration and Blind Hold-out splits by
grouping evaluation images via Union-Find over:
  1. Exact SHA-256 hash
  2. Source post_id (`<12hex>_<post_id>_<page>` or DB origin)
  3. Canonical artist alias (`AliasManager`) when known and small (`<= 15` items)
  4. Perceptual hash (`pHash` Hamming distance <= `phash_threshold`)
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from PIL import Image

from ..aliases import AliasManager
from ..db import Database, jdump, jload, now_iso
from ..workspace import Workspace

POST_ID_RE = re.compile(r"^[0-9a-f]{12}_(\d{10,22})_")

STRATA_TARGET_QUOTAS = {
    "S1_consensus": 70,
    "S2_2d_vs_3d": 50,
    "S3_hybrid_container_content": 70,
    "S4_document_comic_rare": 60,
    "S5_grey_zone_low_res": 50,
}


def _assign_stratum(meta: dict[str, Any], width: int, height: int) -> str:
    folder = str(meta.get("folder") or str(meta.get("key", "")).split("/")[0])
    v_ranked = list(meta.get("vlm_ranked") or [meta.get("vlm_top1") or ""])
    c_top3 = list(meta.get("clip_top3") or [meta.get("clip_top1") or ""])
    v1 = v_ranked[0] if v_ranked else ""
    v2 = v_ranked[1] if len(v_ranked) > 1 else ""
    c1 = c_top3[0] if c_top3 else ""
    rel = str(meta.get("vlm_relevance") or "")

    # S4: Document, Comic, Chart, or rare folders
    if (
        "Documento" in v_ranked[:2]
        or v1 in ("Quadrinho", "Gráfico")
        or folder in ("stylized_ai_or_misc_art", "extras", "charts_infographics_text")
    ):
        return "S4_document_comic_rare"

    # S2: 2D vs 3D divergence
    if (v1 == "Ilustração" and c1 == "Renderização 3D") or v1 == "Renderização 3D":
        return "S2_2d_vs_3d"

    # S3: Hybrid Container vs Content
    pair_top2 = {v1, v2}
    if (
        (v1 in ("Screenshot", "Meme", "Fotografia") and c1 == "Ilustração")
        or ("Ilustração" in pair_top2 and pair_top2 & {"Screenshot", "Meme", "Fotografia"})
        or (v1 == "Fotografia" and c1 == "Renderização 3D")
    ):
        return "S3_hybrid_container_content"

    # S5: Grey zone ('Potencialmente relevante') or low resolution
    if min(width, height) < 384 or (rel == "Potencialmente relevante" and v1 != c1):
        return "S5_grey_zone_low_res"

    # S1: Top-1 Consensus (or remaining standard items)
    if v1 and v1 == c1:
        return "S1_consensus"
    return "S5_grey_zone_low_res"


class EvalGroundTruthManager:
    def __init__(self, ws: Workspace, db: Database, aliases: AliasManager):
        self.ws = ws
        self.db = db
        self.aliases = aliases
        self.calib_manifest = ws.p("state", "eval_calibration_150.json")
        self.blind_manifest = ws.p("state", "eval_blind_holdout_150.json")
        self.audit_manifest = ws.p("state", "eval_cluster_audit.json")

    def build_splits(
        self,
        *,
        sandbox_dir: Path | None = None,
        report_file: Path | None = None,
        total_sample_clusters: int = 300,
        phash_threshold: int = 8,
        seed: int = 2026,
    ) -> dict[str, Any]:
        """Read-only equivalence clustering + zero-leakage stratified split into Calibration & Blind Hold-out."""
        import imagehash

        sdir = sandbox_dir or self.ws.p("sandbox", "prefly_by_category")
        rfile = report_file or self.ws.p("state", "beaverai_vs_clip_report.json")

        report_by_key: dict[str, dict[str, Any]] = {}
        if rfile.is_file():
            rdata = jload(rfile.read_text(encoding="utf-8"), {})
            for it in rdata.get("items") or []:
                if it.get("key"):
                    report_by_key[str(it["key"])] = it

        # Discover images strictly read-only
        files: list[tuple[str, Path]] = []
        if report_by_key:
            for k in sorted(report_by_key.keys()):
                p = sdir / k
                if p.is_file():
                    files.append((k, p))
        elif sdir.is_dir():
            for p in sorted(sdir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    files.append((str(p.relative_to(sdir)), p))

        if not files:
            raise FileNotFoundError(f"No evaluation images found in {sdir}")

        # Optional author lookup from seen_assets / asset_origins by sha256
        amap = self.aliases.alias_map()
        db_author_by_sha: dict[str, str] = {}
        for row in self.db.query("SELECT sha256, platform, author FROM seen_assets WHERE author IS NOT NULL AND author != ''"):
            plat = str(row.get("platform") or "")
            raw_a = str(row.get("author") or "")
            canon = amap.get((plat, raw_a)) or amap.get(("*", raw_a)) or raw_a
            db_author_by_sha[str(row["sha256"])] = canon

        n = len(files)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> bool:
            ra, rb = find(a), find(b)
            if ra == rb:
                return False
            if ra > rb:
                ra, rb = rb, ra
            parent[rb] = ra
            return True

        records: list[dict[str, Any]] = []
        sha_first: dict[str, int] = {}
        post_first: dict[str, int] = {}
        author_indices: dict[str, list[int]] = collections.defaultdict(list)
        phashes: list[Any] = []

        exact_sha_merges = 0
        post_id_merges = 0

        for idx, (key, p) in enumerate(files):
            raw_bytes = p.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            m = POST_ID_RE.match(p.stem)
            post_id = m.group(1) if m else None
            author = db_author_by_sha.get(sha)

            try:
                with Image.open(p) as im:
                    w, h = im.size
                    ph = imagehash.phash(im.convert("RGB"))
            except Exception:
                w, h, ph = 0, 0, None

            phashes.append(ph)
            if sha in sha_first:
                if union(idx, sha_first[sha]):
                    exact_sha_merges += 1
            else:
                sha_first[sha] = idx

            if post_id:
                if post_id in post_first:
                    if union(idx, post_first[post_id]):
                        post_id_merges += 1
                else:
                    post_first[post_id] = idx

            if author:
                author_indices[author].append(idx)

            meta = report_by_key.get(key) or {"key": key, "folder": key.split("/")[0]}
            records.append({
                "idx": idx,
                "key": key,
                "path": str(p.resolve()),
                "sha256": sha,
                "post_id": post_id,
                "author": author,
                "width": w,
                "height": h,
                "phash": str(ph) if ph is not None else None,
                "meta": meta,
                "stratum": _assign_stratum(meta, w, h),
            })

        # Merge small-sample authors (<= 15 images) so style doesn't leak across splits
        author_merges = 0
        for _auth, idxs in author_indices.items():
            if 2 <= len(idxs) <= 15:
                head = idxs[0]
                for other in idxs[1:]:
                    if union(head, other):
                        author_merges += 1

        # Perceptual pHash <= phash_threshold merges
        phash_merges = 0
        for i in range(n):
            if phashes[i] is None:
                continue
            for j in range(i + 1, n):
                if phashes[j] is None or find(i) == find(j):
                    continue
                if (phashes[i] - phashes[j]) <= phash_threshold:
                    if union(i, j):
                        phash_merges += 1

        grouped: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for rec in records:
            grouped[find(rec["idx"])].append(rec)

        clusters_by_stratum: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        all_clusters: list[dict[str, Any]] = []
        for root_idx, members in sorted(grouped.items()):
            # Choose canonical representative: prefer unsuffixed original filename and highest resolution
            members_sorted = sorted(
                members,
                key=lambda r: (
                    bool(re.search(r"_\d+_\d+$", Path(r["key"]).stem)),
                    -(r["width"] * r["height"]),
                    r["key"],
                ),
            )
            canon = members_sorted[0]
            cid = f"cl_{canon['sha256'][:12]}"
            c_obj = {
                "cluster_id": cid,
                "stratum": canon["stratum"],
                "canonical_key": canon["key"],
                "canonical_path": canon["path"],
                "canonical_sha256": canon["sha256"],
                "width": canon["width"],
                "height": canon["height"],
                "vlm_ranked": canon["meta"].get("vlm_ranked"),
                "clip_top3": canon["meta"].get("clip_top3"),
                "vlm_relevance": canon["meta"].get("vlm_relevance"),
                "member_count": len(members_sorted),
                "members": [
                    {"key": m["key"], "sha256": m["sha256"], "post_id": m["post_id"], "author": m["author"]}
                    for m in members_sorted
                ],
            }
            all_clusters.append(c_obj)
            clusters_by_stratum[canon["stratum"]].append(c_obj)

        rng = random.Random(seed)
        quota_sum = float(sum(STRATA_TARGET_QUOTAS.values()))
        use_all = total_sample_clusters >= len(all_clusters)
        scale = 1.0 if use_all else min(1.0, float(total_sample_clusters) / max(1.0, quota_sum))
        calibration: list[dict[str, Any]] = []
        blind_holdout: list[dict[str, Any]] = []
        stratum_stats: dict[str, Any] = {}

        for st_name, base_quota in STRATA_TARGET_QUOTAS.items():
            pool = list(clusters_by_stratum.get(st_name) or [])
            rng.shuffle(pool)
            target_n = len(pool) if use_all else min(len(pool), max(2 if len(pool) >= 2 else len(pool), int(round(base_quota * scale))))
            # Make even when possible so 50/50 split is balanced
            if target_n > 2 and target_n % 2 == 1 and target_n < len(pool):
                target_n += 1
            chosen = pool[:target_n]
            weight = round(len(pool) / float(max(1, len(chosen))), 4) if pool else 1.0
            half = len(chosen) // 2
            cal_part = chosen[:half]
            bld_part = chosen[half:]
            for item in cal_part:
                calibration.append({**item, "split": "calibration", "stratum_weight": weight})
            for item in bld_part:
                blind_holdout.append({**item, "split": "blind_holdout", "stratum_weight": weight})
            stratum_stats[st_name] = {
                "population_clusters": len(pool),
                "sampled_clusters": len(chosen),
                "calibration_clusters": len(cal_part),
                "blind_holdout_clusters": len(bld_part),
                "stratum_weight": weight,
            }

        # Mathematical Zero-Leakage Verification
        cal_cids = {c["cluster_id"] for c in calibration}
        bld_cids = {c["cluster_id"] for c in blind_holdout}
        cal_shas = {m["sha256"] for c in calibration for m in c["members"]}
        bld_shas = {m["sha256"] for c in blind_holdout for m in c["members"]}
        cal_posts = {m["post_id"] for c in calibration for m in c["members"] if m.get("post_id")}
        bld_posts = {m["post_id"] for c in blind_holdout for m in c["members"] if m.get("post_id")}

        assert cal_cids.isdisjoint(bld_cids), "Cluster leakage detected!"
        assert cal_shas.isdisjoint(bld_shas), "SHA-256 leakage detected!"
        assert cal_posts.isdisjoint(bld_posts), "Post ID sibling leakage detected!"

        audit = {
            "generated_at": now_iso(),
            "seed": seed,
            "phash_threshold": phash_threshold,
            "total_files_audited": n,
            "unique_sha256_count": len(sha_first),
            "exact_sha256_merges": exact_sha_merges,
            "post_id_sibling_merges": post_id_merges,
            "small_author_merges": author_merges,
            "phash_variant_merges": phash_merges,
            "independent_clusters_total": len(all_clusters),
            "multi_member_clusters": sum(1 for c in all_clusters if c["member_count"] > 1),
            "files_in_multi_member_clusters": sum(c["member_count"] for c in all_clusters if c["member_count"] > 1),
            "calibration_count": len(calibration),
            "blind_holdout_count": len(blind_holdout),
            "zero_leakage_verified": True,
            "strata": stratum_stats,
        }

        self.calib_manifest.parent.mkdir(parents=True, exist_ok=True)
        self.calib_manifest.write_text(jdump({"split": "calibration", "items": calibration}), encoding="utf-8")
        self.blind_manifest.write_text(jdump({"split": "blind_holdout", "items": blind_holdout}), encoding="utf-8")
        self.audit_manifest.write_text(jdump(audit), encoding="utf-8")

        # Seed rows in eval_ground_truth without overwriting existing human labels
        for entry in [*calibration, *blind_holdout]:
            self.db.execute(
                """
                INSERT INTO eval_ground_truth(cluster_id, canonical_key, split, stratum, stratum_weight)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cluster_id) DO UPDATE SET
                  split=excluded.split,
                  stratum=excluded.stratum,
                  stratum_weight=excluded.stratum_weight
                """,
                (entry["cluster_id"], entry["canonical_key"], entry["split"], entry["stratum"], entry["stratum_weight"]),
            )

        return audit

    def list_ground_truth(self, *, split: str = "", unlabeled_only: bool = False, limit: int = 100) -> dict[str, Any]:
        wheres = ["1=1"]
        params: list[Any] = []
        if split:
            wheres.append("split = ?")
            params.append(split)
        if unlabeled_only:
            wheres.append("labeled_at IS NULL")
        rows = self.db.query(
            f"SELECT * FROM eval_ground_truth WHERE {' AND '.join(wheres)} ORDER BY stratum ASC, cluster_id ASC LIMIT ?",
            [*params, max(1, min(500, int(limit)))],
        )
        for r in rows:
            r["content_types"] = jload(r.pop("content_types_json", None), [])
            r["techniques"] = jload(r.pop("techniques_json", None), [])
        stats = self.db.one(
            """
            SELECT
              COUNT(*) AS total,
              SUM(CASE WHEN labeled_at IS NOT NULL THEN 1 ELSE 0 END) AS labeled,
              SUM(CASE WHEN split='calibration' THEN 1 ELSE 0 END) AS calibration_total,
              SUM(CASE WHEN split='blind_holdout' THEN 1 ELSE 0 END) AS blind_holdout_total
            FROM eval_ground_truth
            """
        ) or {}
        audit = jload(self.audit_manifest.read_text(encoding="utf-8"), {}) if self.audit_manifest.is_file() else {}
        return {"stats": stats, "audit": audit, "items": rows}

    def save_label(
        self,
        *,
        cluster_id: str,
        container_type: str,
        content_types: list[str],
        techniques: list[str] | None = None,
        relevance_illustration_2d: str = "relevant",
        annotator: str = "human",
        notes: str = "",
    ) -> dict[str, Any]:
        existing = self.db.one("SELECT cluster_id FROM eval_ground_truth WHERE cluster_id=?", (cluster_id,))
        if not existing:
            raise KeyError(f"Ground truth cluster '{cluster_id}' not found.")
        now = now_iso()
        self.db.execute(
            """
            UPDATE eval_ground_truth
            SET container_type=?, content_types_json=?, techniques_json=?,
                relevance_illustration_2d=?, annotator=?, notes=?, labeled_at=?
            WHERE cluster_id=?
            """,
            (
                container_type,
                jdump(content_types),
                jdump(techniques or []),
                relevance_illustration_2d,
                annotator,
                notes,
                now,
                cluster_id,
            ),
        )
        row = self.db.one("SELECT * FROM eval_ground_truth WHERE cluster_id=?", (cluster_id,)) or {}
        row["content_types"] = jload(row.pop("content_types_json", None), [])
        row["techniques"] = jload(row.pop("techniques_json", None), [])
        return row
