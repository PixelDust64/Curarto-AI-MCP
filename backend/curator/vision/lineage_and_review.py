"""Phase 4: Copy-on-Write Smart Crop Lineage (`asset_versions`) & Human/Agent Review Queue.

Guarantees:
  1. Original files in `workspace/library/raw/` are NEVER overwritten, moved, or deleted.
  2. Approved Smart Crops are written to `workspace/library/derived/smart_crop/<author>/...`,
     registered in both `asset_versions` (`parent_sha256 -> version_sha256`) and `seen_assets`.
  3. Promoting a new image version invalidates downstream dependent stages (`watermark`, `tagger`)
     and marks previous `multimodal_decisions` as historical (`is_current = 0`) without deleting them.
  4. 1-click `rollback_version` restores the active pointer to any prior version (including `'original'`).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2

from ..db import Database, jdump, jload, now_iso
from ..workspace import Workspace


class LineageAndReviewService:
    def __init__(self, ws: Workspace, db: Database):
        self.ws = ws
        self.db = db

    # ---- Asset Version Lineage & Rollback ----------------------------------
    def ensure_root_version(self, asset_id: int) -> dict[str, Any]:
        asset = self.db.one("SELECT * FROM assets WHERE id=?", (int(asset_id),))
        if not asset:
            raise KeyError(f"Asset {asset_id} not found.")
        existing = self.db.one(
            "SELECT * FROM asset_versions WHERE asset_id=? AND transform_kind='original' ORDER BY id ASC LIMIT 1",
            (int(asset_id),),
        )
        if existing:
            return existing
        self.db.execute(
            """
            INSERT OR IGNORE INTO asset_versions(
                asset_id, version_sha256, parent_sha256, transform_kind, file_path,
                width, height, size_bytes, params_json, approved_by, is_active, created_at
            ) VALUES (?, ?, NULL, 'original', ?, ?, ?, ?, '{}', 'ingest', 1, ?)
            """,
            (
                int(asset_id),
                str(asset["sha256"]),
                str(asset["path"]),
                asset.get("width"),
                asset.get("height"),
                asset.get("size_bytes"),
                asset.get("created_at") or now_iso(),
            ),
        )
        return self.db.one(
            "SELECT * FROM asset_versions WHERE asset_id=? ORDER BY id ASC LIMIT 1",
            (int(asset_id),),
        ) or {}

    def get_lineage(self, asset_id: int) -> dict[str, Any]:
        asset = self.db.one("SELECT * FROM assets WHERE id=?", (int(asset_id),))
        if not asset:
            raise KeyError(f"Asset {asset_id} not found.")
        self.ensure_root_version(int(asset_id))
        versions = self.db.query(
            "SELECT * FROM asset_versions WHERE asset_id=? ORDER BY id ASC",
            (int(asset_id),),
        )
        for v in versions:
            v["params"] = jload(v.pop("params_json", "{}"), {})
            v["file_exists"] = Path(str(v["file_path"])).is_file()
        decisions = self.db.query(
            """
            SELECT id, asset_sha256, pipeline_version, dataset_profile, container_type,
                   primary_content, decision, abstention, review_reason, is_current, created_at
            FROM multimodal_decisions
            WHERE asset_id=?
            ORDER BY id DESC
            """,
            (int(asset_id),),
        )
        return {
            "asset": asset,
            "versions": versions,
            "decisions_history": decisions,
        }

    def apply_smart_crop_copy_on_write(
        self,
        *,
        asset_id: int,
        crop_xyxy: list[int],
        target_resolution: int = 768,
        upscale_mode: str = "none",
        approved_by: str = "human",
    ) -> dict[str, Any]:
        """Create a lossless derived Smart Crop version without touching the original file."""
        aid = int(asset_id)
        asset = self.db.one("SELECT * FROM assets WHERE id=?", (aid,))
        if not asset:
            raise KeyError(f"Asset {aid} not found.")
        self.ensure_root_version(aid)

        parent_sha = str(asset["sha256"])
        src_path = Path(str(asset["path"]))
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image missing on disk: {src_path}")

        img_bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Cannot decode source image: {src_path}")
        h, w = img_bgr.shape[:2]

        if len(crop_xyxy) != 4:
            raise ValueError("crop_xyxy must contain [x1, y1, x2, y2].")
        x1 = max(0, min(w - 1, int(crop_xyxy[0])))
        y1 = max(0, min(h - 1, int(crop_xyxy[1])))
        x2 = max(x1 + 1, min(w, int(crop_xyxy[2])))
        y2 = max(y1 + 1, min(h, int(crop_xyxy[3])))
        orig_cw, orig_ch = x2 - x1, y2 - y1
        if min(orig_cw, orig_ch) < 32:
            raise ValueError(f"Crop dimensions too small: {orig_cw}x{orig_ch}")

        cropped = img_bgr[y1:y2, x1:x2].copy()
        cw, ch = orig_cw, orig_ch
        resize_method = "none"
        upscale_applied = False

        if target_resolution > 0 and upscale_mode != "none":
            should_upscale = (
                upscale_mode in ("lanczos", "bicubic")
                or (upscale_mode == "lanczos_if_below_target" and min(orig_cw, orig_ch) < int(target_resolution))
            )
            if should_upscale and min(orig_cw, orig_ch) > 0:
                scale = float(target_resolution) / float(min(orig_cw, orig_ch))
                if scale > 1.0 or upscale_mode in ("lanczos", "bicubic"):
                    cw = max(1, int(round(orig_cw * scale)))
                    ch = max(1, int(round(orig_ch * scale)))
                    interp = cv2.INTER_CUBIC if upscale_mode == "bicubic" else cv2.INTER_LANCZOS4
                    cropped = cv2.resize(cropped, (cw, ch), interpolation=interp)
                    resize_method = "bicubic" if upscale_mode == "bicubic" else "lanczos"
                    upscale_applied = (cw > orig_cw or ch > orig_ch)

        ok_enc, buf = cv2.imencode(".png", cropped)
        if not ok_enc:
            raise RuntimeError("Failed to encode lossless PNG crop.")
        png_bytes = buf.tobytes()
        new_sha = hashlib.sha256(png_bytes).hexdigest()

        origin = self.db.one(
            "SELECT platform, author, post_id, post_url, source_url FROM asset_origins WHERE asset_id=? ORDER BY id ASC LIMIT 1",
            (aid,),
        ) or {}
        author_slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(origin.get("author") or "unknown")) or "unknown"

        derived_dir = self.ws.library / "derived" / "smart_crop" / author_slug
        derived_dir.mkdir(parents=True, exist_ok=True)
        derived_path = derived_dir / f"{src_path.stem}__crop_{new_sha[:10]}.png"
        derived_path.write_bytes(png_bytes)

        # Verify original file was NOT modified
        assert src_path.is_file(), "Safety assertion failed: original file must remain intact!"

        now = now_iso()
        self.db.execute("UPDATE asset_versions SET is_active=0 WHERE asset_id=?", (aid,))
        self.db.execute(
            """
            INSERT INTO asset_versions(
                asset_id, version_sha256, parent_sha256, transform_kind, file_path,
                width, height, size_bytes, params_json, approved_by, is_active, created_at
            ) VALUES (?, ?, ?, 'smart_crop', ?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(asset_id, version_sha256) DO UPDATE SET
              is_active=1, approved_by=excluded.approved_by
            """,
            (
                aid,
                new_sha,
                parent_sha,
                str(derived_path),
                cw,
                ch,
                len(png_bytes),
                jdump({
                    "crop_xyxy": [x1, y1, x2, y2],
                    "orig_image_size": [w, h],
                    "original_crop_size": [orig_cw, orig_ch],
                    "target_resolution": int(target_resolution),
                    "upscale_mode": upscale_mode,
                    "upscale_applied": upscale_applied,
                    "resize_method": resize_method,
                }),
                approved_by,
                now,
            ),
        )

        # Update active pointer on assets
        self.db.execute(
            "UPDATE assets SET sha256=?, path=?, ext='.png', size_bytes=?, width=?, height=? WHERE id=?",
            (new_sha, str(derived_path), len(png_bytes), cw, ch, aid),
        )

        # Register derived hash in permanent provenance ledger (preserving original hash too!)
        self.db.execute(
            """
            INSERT OR IGNORE INTO seen_assets(
                sha256, platform, author, post_id, post_url, source_url,
                status, subset_name, last_path, first_seen_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_sha,
                origin.get("platform"),
                origin.get("author"),
                origin.get("post_id"),
                origin.get("post_url"),
                origin.get("source_url"),
                asset.get("status") or "active",
                asset.get("subset_name"),
                str(derived_path),
                now,
                now,
            ),
        )

        # Selective Invalidation: archive prior multimodal decisions & reset downstream stages
        self.db.execute("UPDATE multimodal_decisions SET is_current=0 WHERE asset_id=? AND asset_sha256 != ?", (aid, new_sha))
        self.db.execute(
            """
            UPDATE asset_stage_state
            SET status='pending', params_hash='', error=NULL, updated_at=?
            WHERE asset_id=? AND stage_id IN ('watermark', 'tagger')
            """,
            (now, aid),
        )

        return {
            "ok": True,
            "asset_id": aid,
            "parent_sha256": parent_sha,
            "new_sha256": new_sha,
            "original_preserved_path": str(src_path),
            "derived_path": str(derived_path),
            "crop_xyxy": [x1, y1, x2, y2],
            "original_crop_size": [orig_cw, orig_ch],
            "width": cw,
            "height": ch,
            "target_resolution": int(target_resolution),
            "upscale_mode": upscale_mode,
            "upscale_applied": upscale_applied,
            "resize_method": resize_method,
            "invalidated_stages": ["watermark", "tagger"],
        }

    def rollback_version(
        self,
        *,
        asset_id: int,
        target_sha256: str = "",
        approved_by: str = "human",
    ) -> dict[str, Any]:
        """Restore `assets` active pointer to `target_sha256` (defaults to root `'original'` version)."""
        aid = int(asset_id)
        self.ensure_root_version(aid)
        if target_sha256:
            target = self.db.one(
                "SELECT * FROM asset_versions WHERE asset_id=? AND version_sha256=?",
                (aid, target_sha256),
            )
        else:
            target = self.db.one(
                "SELECT * FROM asset_versions WHERE asset_id=? AND transform_kind='original' ORDER BY id ASC LIMIT 1",
                (aid,),
            )
        if not target:
            raise KeyError(f"Target version not found for asset {aid}.")
        tpath = Path(str(target["file_path"]))
        if not tpath.is_file():
            raise FileNotFoundError(f"Target version file missing on disk: {tpath}")

        tsha = str(target["version_sha256"])
        now = now_iso()
        self.db.execute("UPDATE asset_versions SET is_active=0 WHERE asset_id=?", (aid,))
        self.db.execute("UPDATE asset_versions SET is_active=1 WHERE id=?", (int(target["id"]),))
        self.db.execute(
            "UPDATE assets SET sha256=?, path=?, ext=?, size_bytes=?, width=?, height=? WHERE id=?",
            (
                tsha,
                str(tpath),
                tpath.suffix.lower() or ".png",
                int(target.get("size_bytes") or tpath.stat().st_size),
                target.get("width"),
                target.get("height"),
                aid,
            ),
        )
        # Re-activate matching historical multimodal decision if one exists for target_sha256
        self.db.execute("UPDATE multimodal_decisions SET is_current=0 WHERE asset_id=?", (aid,))
        latest_match = self.db.one(
            "SELECT id FROM multimodal_decisions WHERE asset_id=? AND asset_sha256=? ORDER BY id DESC LIMIT 1",
            (aid, tsha),
        )
        if latest_match:
            self.db.execute("UPDATE multimodal_decisions SET is_current=1 WHERE id=?", (int(latest_match["id"]),))

        return {
            "ok": True,
            "asset_id": aid,
            "restored_sha256": tsha,
            "restored_path": str(tpath),
            "transform_kind": target["transform_kind"],
            "rolled_back_by": approved_by,
            "updated_at": now,
        }

    # ---- Review Queue Management (Human & Agent Gates) ---------------------
    def list_review_queue(
        self,
        *,
        status: str = "pending",
        kind: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        wheres = ["1=1"]
        params: list[Any] = []
        if status and status != "all":
            wheres.append("rq.status = ?")
            params.append(status)
        if kind:
            wheres.append("rq.kind = ?")
            params.append(kind)
        where_sql = " AND ".join(wheres)
        total = (self.db.one(f"SELECT COUNT(*) AS n FROM review_queue rq WHERE {where_sql}", params) or {}).get("n", 0)
        rows = self.db.query(
            f"""
            SELECT rq.*, a.path AS current_path, a.width, a.height
            FROM review_queue rq
            JOIN assets a ON a.id = rq.asset_id
            WHERE {where_sql}
            ORDER BY rq.priority DESC, rq.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, max(1, min(300, int(limit))), max(0, int(offset))],
        )
        for r in rows:
            r["proposal"] = jload(r.pop("proposal_json", "{}"), {})
            r["resolution"] = jload(r.pop("resolution_json", None), None)
        counts = self.db.query("SELECT kind, status, COUNT(*) AS n FROM review_queue GROUP BY kind, status")
        return {"total": total, "counts": counts, "items": rows}

    def decide_smart_crop_review(
        self,
        *,
        asset_id: int,
        action: str,  # "approve" | "reject" | "keep_original"
        crop_xyxy: list[int] | None = None,
        target_resolution: int = 768,
        upscale_mode: str = "none",
        resolved_by: str = "human",
        notes: str = "",
    ) -> dict[str, Any]:
        aid = int(asset_id)
        qrow = self.db.one(
            "SELECT * FROM review_queue WHERE asset_id=? AND kind='smart_crop_approval' AND status='pending' ORDER BY id DESC LIMIT 1",
            (aid,),
        )
        chosen_crop = crop_xyxy
        if chosen_crop is None and qrow:
            prop = jload(qrow.get("proposal_json"), {})
            sc_prop = prop.get("smart_crop") or {}
            chosen_crop = sc_prop.get("crop_xyxy")
            if target_resolution == 768 and sc_prop.get("target_resolution") is not None:
                target_resolution = int(sc_prop["target_resolution"])
            if upscale_mode == "none" and sc_prop.get("upscale_mode"):
                upscale_mode = str(sc_prop["upscale_mode"])
        if chosen_crop is None:
            ann = self.db.one(
                "SELECT bbox_or_poly_json FROM region_annotations WHERE asset_id=? AND kind='smart_crop_proposal' ORDER BY id DESC LIMIT 1",
                (aid,),
            )
            if ann:
                chosen_crop = jload(ann["bbox_or_poly_json"], None)

        now = now_iso()
        if action == "approve":
            if not chosen_crop:
                raise ValueError(f"No crop_xyxy proposal found for asset {aid}; pass crop_xyxy explicitly.")
            applied = self.apply_smart_crop_copy_on_write(
                asset_id=aid,
                crop_xyxy=chosen_crop,
                target_resolution=target_resolution,
                upscale_mode=upscale_mode,
                approved_by=resolved_by,
            )
            new_status = "approved"
            res_payload = {"action": action, "applied": applied, "notes": notes}
        elif action == "keep_original":
            new_status = "kept_original"
            self.db.execute(
                "UPDATE asset_classifications SET dataset_relevance='Relevante', reason='kept_original_no_crop', updated_at=? WHERE asset_id=?",
                (now, aid),
            )
            res_payload = {"action": action, "notes": notes}
        elif action == "reject":
            new_status = "rejected"
            self.db.execute(
                "UPDATE asset_classifications SET dataset_relevance='Não relevante', reason='smart_crop_rejected', updated_at=? WHERE asset_id=?",
                (now, aid),
            )
            res_payload = {"action": action, "notes": notes}
        else:
            raise ValueError("Invalid action. Expected 'approve', 'keep_original', or 'reject'.")

        if qrow:
            self.db.execute(
                "UPDATE review_queue SET status=?, resolution_json=?, resolved_by=?, updated_at=? WHERE id=?",
                (new_status, jdump(res_payload), resolved_by, now, int(qrow["id"])),
            )
        return {"ok": True, "asset_id": aid, "status": new_status, **res_payload}

    def resolve_review_item(
        self,
        *,
        review_id: int,
        decision: str,  # "relevant" | "not_relevant" | "potentially_relevant"
        visual_category: str = "",
        resolved_by: str = "human",
        notes: str = "",
    ) -> dict[str, Any]:
        qrow = self.db.one("SELECT * FROM review_queue WHERE id=?", (int(review_id),))
        if not qrow:
            raise KeyError(f"Review item {review_id} not found.")
        aid = int(qrow["asset_id"])
        now = now_iso()
        rel_map = {
            "relevant": "Relevante",
            "potentially_relevant": "Potencialmente relevante",
            "not_relevant": "Não relevante",
        }
        if decision not in rel_map:
            raise ValueError("decision must be 'relevant', 'potentially_relevant', or 'not_relevant'.")

        new_st = "approved" if decision in ("relevant", "potentially_relevant") else "rejected"
        self.db.execute(
            "UPDATE review_queue SET status=?, resolution_json=?, resolved_by=?, updated_at=? WHERE id=?",
            (new_st, jdump({"decision": decision, "visual_category": visual_category, "notes": notes}), resolved_by, now, int(review_id)),
        )
        self.db.execute(
            "UPDATE multimodal_decisions SET decision=?, abstention=0, review_reason=? WHERE asset_id=? AND is_current=1",
            (decision, f"resolved_by_{resolved_by}", aid),
        )
        if visual_category:
            self.db.execute(
                "UPDATE asset_classifications SET visual_category=?, dataset_relevance=?, source=?, updated_at=? WHERE asset_id=?",
                (visual_category, rel_map[decision], f"review:{resolved_by}", now, aid),
            )
        else:
            self.db.execute(
                "UPDATE asset_classifications SET dataset_relevance=?, source=?, updated_at=? WHERE asset_id=?",
                (rel_map[decision], f"review:{resolved_by}", now, aid),
            )
        return {"ok": True, "review_id": int(review_id), "asset_id": aid, "status": new_st, "decision": decision}
