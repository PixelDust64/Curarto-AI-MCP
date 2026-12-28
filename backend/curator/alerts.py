"""Alertas ao usuário (bloqueios, CAPTCHA, cookies expirados, falhas de atualização)."""
from __future__ import annotations

from typing import Any

from .db import Database, now_iso
from .events import EventBus


class Alerts:
    def __init__(self, db: Database, bus: EventBus):
        self.db = db
        self.bus = bus

    def raise_(self, kind: str, message: str, *, level: str = "warning", platform: str | None = None,
               job_id: str | None = None, item_id: int | None = None, dedupe: bool = True) -> int:
        if dedupe:
            existing = self.db.one(
                "SELECT id FROM alerts WHERE resolved=0 AND kind=? AND IFNULL(platform,'')=IFNULL(?, '') "
                "AND IFNULL(job_id,'')=IFNULL(?, '') ORDER BY id DESC LIMIT 1",
                (kind, platform, job_id),
            )
            if existing:
                self.db.execute("UPDATE alerts SET ts=?, message=? WHERE id=?", (now_iso(), message, existing["id"]))
                self.bus.publish("alert", self.get(existing["id"]))
                return existing["id"]
        aid = self.db.execute(
            "INSERT INTO alerts(ts, level, kind, platform, job_id, item_id, message) VALUES (?,?,?,?,?,?,?)",
            (now_iso(), level, kind, platform, job_id, item_id, message),
        )
        self.bus.publish("alert", self.get(aid))
        return aid

    def get(self, alert_id: int) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM alerts WHERE id=?", (alert_id,))

    def list(self, include_resolved: bool = False, limit: int = 200) -> list[dict[str, Any]]:
        where = "" if include_resolved else "WHERE resolved=0"
        return self.db.query(f"SELECT * FROM alerts {where} ORDER BY id DESC LIMIT ?", (limit,))

    def resolve(self, alert_id: int) -> None:
        self.db.execute("UPDATE alerts SET resolved=1 WHERE id=?", (alert_id,))
        self.bus.publish("alert_resolved", {"id": alert_id})

    def resolve_platform(self, platform: str) -> None:
        self.db.execute("UPDATE alerts SET resolved=1 WHERE platform=? AND resolved=0", (platform,))
        self.bus.publish("alert_resolved", {"platform": platform})
