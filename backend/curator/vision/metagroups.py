"""Preset Metagroups, Natural-Language/Regex Rule Parser & Batch Actions for Agents.

Eliminates repetitive query/loop boilerplate for AI agents by providing:
  1. Built-in reusable metagroup presets (e.g. `x_memes`, `low_res_below_512`, `high_res_active`,
     `uncertain_needs_review`, `recoverable_smart_crops`, `untagged_active`).
  2. Deterministic PT/EN regex parser (`parse_rule_query`) turning commands like:
     - "traga todas as imagens com resolução superior a 1024"
     - "coloque todas as imagens do X marcadas como memes para análise"
     - "images from pixiv classified as illustration below 768px"
     into structured SQL filters.
  3. Safe batch execution (`apply_action`) over matched assets (`send_to_review`, `create_subset`,
     `classify_multimodal`, `watermark_preview`, `upscale`, `retention_purge`).
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from ..aliases import AliasManager
from ..db import Database, jdump, now_iso
from ..ingest import Ingestor

BUILTIN_METAGROUPS: dict[str, dict[str, Any]] = {
    "high_res_active": {
        "label": "High-Resolution Active Images (>= 1024px)",
        "description": "Active images whose min(width, height) >= 1024 px.",
        "filters": {"status": "active", "res_mode": "above", "res_threshold": 1024},
    },
    "low_res_below_512": {
        "label": "Low-Resolution Active Images (< 512px)",
        "description": "Active images with width or height below 512 px (candidates for FSR upscale or review).",
        "filters": {"status": "active", "res_mode": "below", "res_threshold": 512},
    },
    "x_memes": {
        "label": "X / Twitter Memes",
        "description": "Images from platform 'x' classified as Meme (for analysis, crop check, or selective retention).",
        "filters": {"status": "active", "platform": "x", "visual_category": "Meme"},
    },
    "uncertain_needs_review": {
        "label": "Uncertain / Needs Human Review",
        "description": "Assets classified as 'Incerto' or abstained as 'uncertain'.",
        "filters": {"status": "active", "dataset_relevance": "Incerto"},
    },
    "recoverable_smart_crops": {
        "label": "Recoverable by Smart Crop",
        "description": "Hybrid containers whose inner artwork passed Smart Crop guardrails (`decision='recoverable_by_crop'`).",
        "filters": {"status": "active", "decision": "recoverable_by_crop"},
    },
    "untagged_active": {
        "label": "Untagged Active Images (Missing .txt)",
        "description": "Active images that do not yet have a .txt caption sidecar on disk.",
        "filters": {"status": "active", "has_txt": False},
    },
    "quarantined_memes": {
        "label": "Quarantined Memes (Retention Candidates)",
        "description": "Quarantined images classified as Meme eligible for selective tombstone purge.",
        "filters": {"status": "quarantined", "visual_category": "Meme"},
    },
}

_PLATFORM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(do|da|from|on|platform[:=]?)\s*(x|twitter)\b|\bno\s+x\b", re.I), "x"),
    (re.compile(r"\b(pawchive)\b", re.I), "pawchive"),
    (re.compile(r"\b(pixiv)\b", re.I), "pixiv"),
    (re.compile(r"\b(instagram|insta)\b", re.I), "instagram"),
    (re.compile(r"\b(reddit)\b", re.I), "reddit"),
    (re.compile(r"\b(bluesky|bsky)\b", re.I), "bluesky"),
    (re.compile(r"\b(artstation)\b", re.I), "artstation"),
    (re.compile(r"\b(danbooru|e621|gelbooru|safebooru)\b", re.I), "__group1__"),
    (re.compile(r"\b(huggingface|hf)\b", re.I), "huggingface"),
]

_CATEGORY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmemes?\b", re.I), "Meme"),
    (re.compile(r"\b(ilustraco|ilustracao|ilustracoes|illustration|illustrations|arte|artworks?)\b", re.I), "Ilustração"),
    (re.compile(r"\b(screenshots?|prints?|capturas?)\b", re.I), "Screenshot"),
    (re.compile(r"\b(fotografia|fotografias|fotos?|photos?|photography)\b", re.I), "Fotografia"),
    (re.compile(r"\b(documentos?|documents?|docs?)\b", re.I), "Documento"),
    (re.compile(r"\b(graficos?|charts?|infograficos?)\b", re.I), "Gráfico"),
    (re.compile(r"\b(quadrinhos?|comics?|tirinhas?)\b", re.I), "Quadrinho"),
    (re.compile(r"\b(renderizacao\s*3d|render\s*3d|3d_render|\b3d\b)\b", re.I), "Renderização 3D"),
]

_RELEVANCE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(incertas?|incertos?|uncertain|ambigu[oa]s?|duvid[oa]s?)\b", re.I), "Incerto"),
    (re.compile(r"\b(nao\s+relevantes?|irrelevantes?|not_relevant|slop|lixo)\b", re.I), "Não relevante"),
    (re.compile(r"\b(potencialmente\s+relevantes?|potentially_relevant)\b", re.I), "Potencialmente relevante"),
    (re.compile(r"\b(relevantes?|relevant)\b", re.I), "Relevante"),
]


def _strip_accents(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def parse_rule_query(rule_text: str) -> dict[str, Any]:
    """Parse a PT/EN natural-language rule into structured metagroup filters + suggested action."""
    raw = (rule_text or "").strip()
    norm = _strip_accents(raw)
    filters: dict[str, Any] = {"status": "active"}
    suggested_action: str | None = None

    # 1. Resolution regexes:
    # "resolucao superior a 1024", "acima de 768", "maior que 1024", ">= 1024px", "above 1024"
    m_above = re.search(
        r"(?:resolucao|resolution|tamanho|size)?\s*(?:superior\s+a|maior(?:\s+ou\s+igual)?\s+(?:a|que)|acima\s+de|above|over|>=?)\s*(\d{2,5})\s*(?:px)?",
        norm,
        re.I,
    )
    m_below = re.search(
        r"(?:resolucao|resolution|tamanho|size)?\s*(?:inferior\s+a|menor(?:\s+ou\s+igual)?\s+(?:a|que)|abaixo\s+de|below|under|<=?)\s*(\d{2,5})\s*(?:px)?",
        norm,
        re.I,
    )
    if m_above:
        filters["res_mode"] = "above"
        filters["res_threshold"] = int(m_above.group(1))
    elif m_below:
        filters["res_mode"] = "below"
        filters["res_threshold"] = int(m_below.group(1))

    # 2. Platform regexes
    for pat, plat in _PLATFORM_PATTERNS:
        m = pat.search(norm)
        if m:
            filters["platform"] = m.group(1).lower() if plat == "__group1__" else plat
            break

    # 3. Visual category regexes
    for pat, cat in _CATEGORY_PATTERNS:
        if pat.search(norm):
            filters["visual_category"] = cat
            break

    # 4. Relevance / decision regexes
    if re.search(r"\b(smart\s*crop|recoverable_by_crop|recortaveis?)\b", norm, re.I):
        filters["decision"] = "recoverable_by_crop"
    else:
        for pat, rel in _RELEVANCE_PATTERNS:
            if pat.search(norm):
                filters["dataset_relevance"] = rel
                break

    # 5. Status / untagged / author / subset
    if re.search(r"\b(quarentenad[oa]s?|quarantined)\b", norm, re.I):
        filters["status"] = "quarantined"
    if re.search(r"\b(sem\s+caption|sem\s+tags?|untagged|no\s+txt)\b", norm, re.I):
        filters["has_txt"] = False
    elif re.search(r"\b(com\s+caption|com\s+tags?|tagged)\b", norm, re.I):
        filters["has_txt"] = True

    m_auth = re.search(r"\b(?:artista|artist|autor|author)[:=\s]+([A-Za-z0-9_.-]{2,40})", norm, re.I)
    if m_auth:
        filters["author"] = m_auth.group(1)

    m_sub = re.search(r"\b(?:subset)[:=\s]+([A-Za-z0-9_.-]{2,40})", norm, re.I)
    if m_sub:
        filters["subset_name"] = m_sub.group(1)

    m_tag = re.search(r"\b(?:tag|tags)[:=\s]+([A-Za-z0-9_.,+-]{2,60})", norm, re.I)
    if m_tag:
        filters["tags_query"] = m_tag.group(1)

    m_stage = re.search(r"\b(?:stage|etapa)[:=\s]+([a-z_]+)[:=\s]+(pending|done|failed|needs_review|skipped)\b", norm, re.I)
    if m_stage:
        filters["stage_id"] = m_stage.group(1).lower()
        filters["stage_status"] = m_stage.group(2).lower()

    # 6. Suggested batch action if expressed in command
    if re.search(r"\b(para\s+analise|para\s+revisao|for\s+review|review_queue)\b", norm, re.I):
        suggested_action = "send_to_review"
    elif re.search(r"\b(upscale|fsr|ampliar)\b", norm, re.I):
        suggested_action = "upscale"
    elif re.search(r"\b(watermark|marca\s*d'?agua)\b", norm, re.I):
        suggested_action = "watermark_preview"
    elif re.search(r"\b(subset|criar\s+subset)\b", norm, re.I) and "subset_name" not in filters:
        suggested_action = "create_subset"

    return {
        "raw_rule": raw,
        "parsed_filters": filters,
        "suggested_action": suggested_action,
    }


class MetagroupService:
    def __init__(
        self,
        *,
        db: Database,
        aliases: AliasManager,
        ingestor: Ingestor,
        multimodal: Any = None,
        watermark_qa: Any = None,
        upscaler: Any = None,
        retention: Any = None,
    ):
        self.db = db
        self.aliases = aliases
        self.ingestor = ingestor
        self.multimodal = multimodal
        self.watermark_qa = watermark_qa
        self.upscaler = upscaler
        self.retention = retention

    def list_presets(self) -> dict[str, Any]:
        custom_rows = self.db.query("SELECT id, name, payload_json, created_at FROM presets WHERE kind='metagroup_rule' ORDER BY id DESC")
        custom_rules: dict[str, Any] = {}
        for r in custom_rows:
            try:
                import json
                payload = json.loads(r["payload_json"]) if r.get("payload_json") else {}
            except Exception:
                payload = {}
            custom_rules[str(r["name"])] = {
                "id": int(r["id"]),
                "label": str(r["name"]),
                "custom": True,
                "created_at": r.get("created_at"),
                **payload,
            }
        return {
            "presets": {**BUILTIN_METAGROUPS, **custom_rules},
            "builtin_ids": list(BUILTIN_METAGROUPS.keys()),
            "custom_ids": list(custom_rules.keys()),
            "example_rules": [
                "traga todas as imagens com resolução superior a 1024",
                "imagens com resolução inferior a 512",
                "coloque todas as imagens do X marcadas como memes para análise",
                "imagens do pawchive marcadas como ilustração sem caption",
                "imagens incertas para revisão",
                "tags:solo stage:watermark:pending",
            ],
            "supported_actions": [
                "send_to_review",
                "create_subset",
                "classify_multimodal",
                "watermark_preview",
                "upscale",
                "retention_purge",
            ],
        }

    def save_rule(
        self,
        *,
        name: str,
        description: str = "",
        rule_text: str | None = None,
        filters: dict[str, Any] | None = None,
        default_action: str | None = None,
    ) -> dict[str, Any]:
        clean = name.strip()
        if not clean:
            raise ValueError("Rule name is required.")
        if clean in BUILTIN_METAGROUPS:
            raise ValueError(f"'{clean}' is a built-in preset name; choose a distinct custom rule name.")
        merged_filters: dict[str, Any] = {}
        if rule_text:
            merged_filters.update(parse_rule_query(rule_text)["parsed_filters"])
        if filters:
            merged_filters.update({k: v for k, v in filters.items() if v is not None})
        payload = {
            "description": description or rule_text or "Custom reusable metagroup rule",
            "rule_text": rule_text or "",
            "filters": merged_filters,
            "default_action": default_action,
        }
        existing = self.db.one("SELECT id FROM presets WHERE kind='metagroup_rule' AND name=?", (clean,))
        if existing:
            self.db.execute("UPDATE presets SET payload_json=? WHERE id=?", (jdump(payload), int(existing["id"])))
            rid = int(existing["id"])
        else:
            rid = self.db.execute(
                "INSERT INTO presets(name, kind, payload_json, created_at) VALUES (?, 'metagroup_rule', ?, ?)",
                (clean, jdump(payload), now_iso()),
            )
        return {"ok": True, "id": rid, "name": clean, **payload}

    def delete_rule(self, name_or_id: str) -> dict[str, Any]:
        if str(name_or_id).isdigit():
            self.db.execute("DELETE FROM presets WHERE kind='metagroup_rule' AND id=?", (int(name_or_id),))
        else:
            self.db.execute("DELETE FROM presets WHERE kind='metagroup_rule' AND name=?", (str(name_or_id),))
        return {"ok": True, "deleted": name_or_id}

    def _resolve_named_preset(self, pid: str) -> dict[str, Any]:
        if pid in BUILTIN_METAGROUPS:
            return dict(BUILTIN_METAGROUPS[pid]["filters"])
        row = self.db.one("SELECT payload_json FROM presets WHERE kind='metagroup_rule' AND name=?", (pid,))
        if row:
            import json
            pl = json.loads(row["payload_json"]) if row.get("payload_json") else {}
            return dict(pl.get("filters") or {})
        raise KeyError(f"Unknown metagroup preset/rule '{pid}'.")

    def _build_clause(self, fdict: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
        """Build a single SQL WHERE clause + params for one filter specification."""
        wheres = ["a.media_type = 'image'"]
        params: list[Any] = []
        status_val = str(fdict.get("status") or "active")
        wheres.append("a.status = ?")
        params.append(status_val)

        if fdict.get("platform"):
            wheres.append("EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND ao.platform=?)")
            params.append(str(fdict["platform"]))

        if fdict.get("author"):
            group = self.aliases.resolve_author_group(str(fdict["author"]))
            ph = ",".join("?" for _ in group)
            wheres.append(
                f"EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND (ao.author IN ({ph}) OR ao.author LIKE ?))"
            )
            params.extend([*group, f"%{fdict['author']}%"])

        if fdict.get("source_url_like"):
            wheres.append(
                "EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND (ao.source_url LIKE ? OR ao.post_url LIKE ?))"
            )
            pat = f"%{fdict['source_url_like']}%"
            params.extend([pat, pat])

        if fdict.get("tags_query"):
            wheres.append(
                "EXISTS (SELECT 1 FROM asset_origins ao WHERE ao.asset_id=a.id AND (ao.tags LIKE ? OR ao.text LIKE ?))"
            )
            tpat = f"%{fdict['tags_query']}%"
            params.extend([tpat, tpat])

        if fdict.get("subset_name"):
            wheres.append("a.subset_name = ?")
            params.append(str(fdict["subset_name"]))

        res_mode = str(fdict.get("res_mode") or "")
        res_thr = int(fdict.get("res_threshold") or 0)
        if res_thr > 0 and res_mode == "above":
            wheres.append("(a.width IS NOT NULL AND a.height IS NOT NULL AND MIN(a.width, a.height) >= ?)")
            params.append(res_thr)
        elif res_thr > 0 and res_mode == "below":
            wheres.append("(a.width IS NOT NULL AND a.height IS NOT NULL AND (a.width < ? OR a.height < ?))")
            params.extend([res_thr, res_thr])

        if fdict.get("visual_category"):
            wheres.append(
                "EXISTS (SELECT 1 FROM asset_classifications ac WHERE ac.asset_id=a.id AND ac.visual_category=?)"
            )
            params.append(str(fdict["visual_category"]))

        if fdict.get("dataset_relevance"):
            wheres.append(
                "(EXISTS (SELECT 1 FROM asset_classifications ac WHERE ac.asset_id=a.id AND ac.dataset_relevance=?) "
                + (
                    "OR EXISTS (SELECT 1 FROM multimodal_decisions md WHERE md.asset_id=a.id AND md.is_current=1 AND md.decision='uncertain')"
                    if fdict["dataset_relevance"] == "Incerto"
                    else ""
                )
                + ")"
            )
            params.append(str(fdict["dataset_relevance"]))

        if fdict.get("decision"):
            wheres.append(
                "EXISTS (SELECT 1 FROM multimodal_decisions md WHERE md.asset_id=a.id AND md.is_current=1 AND md.decision=?)"
            )
            params.append(str(fdict["decision"]))

        if fdict.get("stage_id"):
            st_status = str(fdict.get("stage_status") or "pending")
            if st_status == "pending":
                wheres.append(
                    "(NOT EXISTS (SELECT 1 FROM asset_stage_state ass WHERE ass.asset_id=a.id AND ass.stage_id=?) "
                    "OR EXISTS (SELECT 1 FROM asset_stage_state ass WHERE ass.asset_id=a.id AND ass.stage_id=? AND ass.status='pending'))"
                )
                params.extend([str(fdict["stage_id"]), str(fdict["stage_id"])])
            else:
                wheres.append(
                    "EXISTS (SELECT 1 FROM asset_stage_state ass WHERE ass.asset_id=a.id AND ass.stage_id=? AND ass.status=?)"
                )
                params.extend([str(fdict["stage_id"]), st_status])

        return f"({' AND '.join(wheres)})", params, fdict

    def query(
        self,
        *,
        preset_id: str | None = None,
        preset_ids: list[str] | None = None,
        combine_mode: str = "AND",  # AND | OR
        rule_text: str | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        specs: list[dict[str, Any]] = []
        parsed_info: dict[str, Any] | None = None

        all_pids = list(preset_ids or [])
        if preset_id and preset_id not in all_pids:
            all_pids.insert(0, preset_id)
        for pid in all_pids:
            specs.append(self._resolve_named_preset(pid))

        if rule_text:
            parsed_info = parse_rule_query(rule_text)
            specs.append(parsed_info["parsed_filters"])
        if filters:
            specs.append({k: v for k, v in filters.items() if v is not None})
        if not specs:
            specs.append({"status": "active"})

        mode = str(combine_mode or "AND").upper()
        if mode == "OR" and len(specs) > 1:
            or_clauses: list[str] = []
            params: list[Any] = []
            for sp in specs:
                cl, pr, _ = self._build_clause(sp)
                or_clauses.append(cl)
                params.extend(pr)
            where_sql = f"({' OR '.join(or_clauses)})"
            merged_summary: dict[str, Any] = {"combine_mode": "OR", "specs": specs}
        else:
            merged: dict[str, Any] = {"status": "active"}
            for sp in specs:
                merged.update(sp)
            where_sql, params, merged_summary = self._build_clause(merged)

        rows = self.db.query(
            f"""
            SELECT a.id, a.sha256, a.path, a.width, a.height, a.status, a.subset_name,
                   (SELECT ao.platform FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS platform,
                   (SELECT ao.author FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS author,
                   (SELECT ao.tags FROM asset_origins ao WHERE ao.asset_id=a.id ORDER BY ao.id ASC LIMIT 1) AS tags,
                   (SELECT ac.visual_category FROM asset_classifications ac WHERE ac.asset_id=a.id LIMIT 1) AS visual_category,
                   (SELECT ac.dataset_relevance FROM asset_classifications ac WHERE ac.asset_id=a.id LIMIT 1) AS dataset_relevance
            FROM assets a
            WHERE {where_sql}
            ORDER BY a.id DESC
            """,
            params,
        )

        # Optional disk-side filter (`has_txt`) & regex on tags/filename
        if mode == "AND":
            if "has_txt" in merged_summary and merged_summary["has_txt"] is not None:
                want_txt = bool(merged_summary["has_txt"])
                rows = [r for r in rows if Path(str(r["path"])).with_suffix(".txt").is_file() == want_txt]
            if merged_summary.get("tags_regex"):
                rx = re.compile(str(merged_summary["tags_regex"]), re.I)
                rows = [
                    r for r in rows
                    if rx.search(str(r.get("tags") or ""))
                    or (Path(str(r["path"])).with_suffix(".txt").is_file()
                        and rx.search(Path(str(r["path"])).with_suffix(".txt").read_text(encoding="utf-8", errors="replace")))
                ]
            if merged_summary.get("filename_regex"):
                frx = re.compile(str(merged_summary["filename_regex"]), re.I)
                rows = [r for r in rows if frx.search(Path(str(r["path"])).name)]

        total = len(rows)
        page = rows[max(0, int(offset)) : max(0, int(offset)) + max(1, min(1000, int(limit)))]
        return {
            "total": total,
            "filters_applied": merged_summary,
            "parsed": parsed_info,
            "asset_ids": [int(r["id"]) for r in page],
            "items": page,
        }

    def apply_action(
        self,
        *,
        action: str,
        preset_id: str | None = None,
        preset_ids: list[str] | None = None,
        combine_mode: str = "AND",
        rule_text: str | None = None,
        filters: dict[str, Any] | None = None,
        action_params: dict[str, Any] | None = None,
        max_items: int = 200,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Select a metagroup (single or combined) and preview (`dry_run=True`) or apply a batch action."""
        qres = self.query(
            preset_id=preset_id,
            preset_ids=preset_ids,
            combine_mode=combine_mode,
            rule_text=rule_text,
            filters=filters,
            limit=max(1, min(2000, int(max_items))),
            offset=0,
        )
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "action": action,
                "matched": qres["total"],
                "would_process": len(qres["asset_ids"]),
                "filters_applied": qres["filters_applied"],
                "preview_asset_ids": qres["asset_ids"][:25],
            }
        items = qres["items"]
        asset_ids = qres["asset_ids"]
        params = action_params or {}

        if not asset_ids:
            return {"ok": True, "action": action, "matched": 0, "processed": 0, "filters_applied": qres["filters_applied"]}

        if action == "send_to_review":
            now = now_iso()
            reason = str(params.get("reason") or rule_text or preset_id or "metagroup_analysis")
            queued = 0
            for it in items:
                aid = int(it["id"])
                self.db.execute(
                    "UPDATE review_queue SET status='superseded', updated_at=? WHERE asset_id=? AND kind='metagroup_analysis' AND status='pending'",
                    (now, aid),
                )
                self.db.execute(
                    """
                    INSERT INTO review_queue(asset_id, asset_sha256, kind, status, priority, reason, proposal_json, created_at, updated_at)
                    VALUES (?, ?, 'metagroup_analysis', 'pending', ?, ?, ?, ?, ?)
                    """,
                    (aid, str(it["sha256"]), int(params.get("priority", 70)), reason, jdump({"metagroup": qres["filters_applied"]}), now, now),
                )
                queued += 1
            return {"ok": True, "action": action, "matched": qres["total"], "processed": queued, "reason": reason}

        if action == "create_subset":
            name = str(params.get("name") or preset_id or "metagroup_subset").strip()
            sub = self.ingestor.save_subset(name, asset_ids, description=str(rule_text or preset_id or ""), filters=qres["filters_applied"])
            return {"ok": True, "action": action, "matched": qres["total"], "processed": len(asset_ids), "subset": sub}

        if action == "classify_multimodal":
            if not self.multimodal:
                raise RuntimeError("MultimodalDecisionService not wired.")
            out = []
            for aid in asset_ids:
                out.append(self.multimodal.classify_asset(asset_id=aid, dataset_profile=str(params.get("dataset_profile") or "illustration_2d")))
            return {"ok": True, "action": action, "matched": qres["total"], "processed": len(out), "results": out[:20]}

        if action == "watermark_preview":
            if not self.watermark_qa:
                raise RuntimeError("WatermarkQAManager not wired.")
            sample_paths = [str(it["path"]) for it in items[: int(params.get("limit", 6))]]
            prev = self.watermark_qa.run_preview(paths=sample_paths, limit=len(sample_paths))
            return {"ok": True, "action": action, "matched": qres["total"], "processed": len(prev.get("items") or []), "preview": prev}

        if action == "upscale":
            if not self.upscaler:
                raise RuntimeError("UpscalerService not wired.")
            up_results = []
            for it in items:
                up_results.append(
                    self.upscaler.upscale_image(
                        Path(str(it["path"])),
                        engine=str(params.get("engine") or "fsr-1.0"),
                        scale=float(params.get("scale", 2.0)),
                        color_boost=bool(params.get("color_boost", False)),
                    )
                )
            return {"ok": True, "action": action, "matched": qres["total"], "processed": len(up_results), "results": up_results[:20]}

        if action == "retention_purge":
            if not self.retention:
                raise RuntimeError("RetentionManager not wired.")
            res = self.retention.purge_to_tombstone(
                asset_ids,
                category=str(params.get("category") or qres["filters_applied"].get("visual_category") or "Meme"),
                reason=str(params.get("reason") or rule_text or preset_id or "metagroup_retention"),
                allow_delete=bool(params.get("allow_delete", False)),
                actor="metagroup_agent",
            )
            return {"ok": True, "action": action, "matched": qres["total"], **res}

        raise ValueError(f"Unsupported metagroup action '{action}'.")
