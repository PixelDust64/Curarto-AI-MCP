"""Orquestrador persistente e retomável de Jobs de Coleta.

Garantias:
- Concorrência máxima = 1 por plataforma (não dispara requisições paralelas contra o mesmo site).
- Intervalos aleatórios entre itens da mesma plataforma (`sleep_item`).
- Respeito a `cooldown_until` (HTTP 429) e `paused` (CAPTCHA/checkpoint).
- Rotação automática de credenciais quando uma expira/falha por autenticação;
  alerta imediato (`needs_action`) quando nenhuma credencial válida resta ou há CAPTCHA.
- Retomada limpa após reinício do servidor.
"""
from __future__ import annotations

import random
import threading
import time
import uuid
from typing import Any

from .alerts import Alerts
from .collect.booru_runner import run_booru_item
from .collect.classifier import classify_url
from .collect.credentials import CredentialManager
from .collect.gallery_dl_runner import RunResult, run_gallery_dl_item
from .collect.hf_runner import run_huggingface_item
from .collect.platforms import PlatformRegistry
from .collect.playwright_runner import run_playwright_firefox_item
from .config import Settings
from .db import Database, jdump, jload, now_iso
from .events import EventBus
from .ingest import Ingestor
from .workspace import Workspace


class JobManager:
    def __init__(
        self,
        *,
        ws: Workspace,
        settings: Settings,
        db: Database,
        bus: EventBus,
        alerts: Alerts,
        platforms: PlatformRegistry,
        credentials: CredentialManager,
        ingestor: Ingestor,
    ):
        self.ws = ws
        self.settings = settings
        self.db = db
        self.bus = bus
        self.alerts = alerts
        self.platforms = platforms
        self.credentials = credentials
        self.ingestor = ingestor

        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._busy_platforms: set[str] = set()
        self._item_cancels: dict[int, threading.Event] = {}
        self._active_workers = 0

        self._recover_interrupted()
        self._scheduler_thread = threading.Thread(target=self._loop, name="curator-scheduler", daemon=True)

    def start(self) -> None:
        if not self._scheduler_thread.is_alive():
            self._scheduler_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._lock:
            for ev in self._item_cancels.values():
                ev.set()

    def _recover_interrupted(self) -> None:
        self.db.execute("UPDATE job_items SET status='queued' WHERE status IN ('running', 'waiting')")
        self.db.execute("UPDATE jobs SET status='queued', updated_at=? WHERE status='running'", (now_iso(),))

    # ---- Criação e controle de jobs ----------------------------------------
    def create_collect_job(
        self,
        *,
        name: str,
        urls: list[str],
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        opts = options or {}
        cleaned = [u.strip() for u in urls if u and u.strip()]
        if not cleaned:
            raise ValueError("No valid URLs provided for job.")

        job_id = uuid.uuid4().hex[:12]
        now = now_iso()
        classified = [classify_url(u) for u in cleaned]

        self.db.execute(
            """
            INSERT INTO jobs(id, kind, name, status, options_json, total, done, failed, downloaded, created_at, updated_at)
            VALUES (?, 'collect', ?, 'queued', ?, ?, 0, 0, 0, ?, ?)
            """,
            (job_id, name.strip() or f"Collect {job_id[:6]}", jdump(opts), len(classified), now, now),
        )

        rows = []
        for idx, cl in enumerate(classified, start=1):
            engine = opts.get("force_engine") or cl.engine
            rows.append((
                job_id, idx, cl.raw, cl.normalized_url, cl.platform,
                cl.kind, cl.identifier, engine, jdump(opts), "queued",
            ))
        self.db.executemany(
            """
            INSERT INTO job_items(
                job_id, seq, url, normalized_url, platform, kind, identifier, engine, options_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._log(job_id, None, "info", f"Job created with {len(rows)} target(s).")
        job = self.get_job(job_id)
        self.bus.publish("job", job)
        self._wake.set()
        return job

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
        for r in rows:
            r["options"] = jload(r.pop("options_json", "{}"), {})
        return rows

    def get_job(self, job_id: str) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not row:
            raise KeyError(f"Job {job_id} not found")
        row["options"] = jload(row.pop("options_json", "{}"), {})
        items = self.db.query("SELECT * FROM job_items WHERE job_id=? ORDER BY seq ASC", (job_id,))
        for it in items:
            it["options"] = jload(it.pop("options_json", "{}"), {})
        row["items"] = items
        row["logs"] = self.db.query(
            "SELECT * FROM job_logs WHERE job_id=? ORDER BY id DESC LIMIT 150", (job_id,)
        )[::-1]
        return row

    def pause_job(self, job_id: str) -> dict[str, Any]:
        self.db.execute("UPDATE jobs SET status='paused', updated_at=? WHERE id=?", (now_iso(), job_id))
        running = self.db.query("SELECT id FROM job_items WHERE job_id=? AND status='running'", (job_id,))
        with self._lock:
            for r in running:
                ev = self._item_cancels.get(int(r["id"]))
                if ev:
                    ev.set()
        self.db.execute("UPDATE job_items SET status='queued' WHERE job_id=? AND status='running'", (job_id,))
        self._log(job_id, None, "info", "Job paused by user.")
        job = self.get_job(job_id)
        self.bus.publish("job", job)
        return job

    def resume_job(self, job_id: str) -> dict[str, Any]:
        self.db.execute(
            "UPDATE job_items SET status='queued', next_attempt_at=0 WHERE job_id=? AND status IN ('needs_action', 'failed')",
            (job_id,),
        )
        self.db.execute("UPDATE jobs SET status='queued', error=NULL, updated_at=? WHERE id=?", (now_iso(), job_id))
        self._log(job_id, None, "info", "Job resumed.")
        self._recompute_job(job_id)
        self._wake.set()
        return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        self.db.execute(
            "UPDATE jobs SET status='cancelled', finished_at=?, updated_at=? WHERE id=?",
            (now_iso(), now_iso(), job_id),
        )
        running = self.db.query("SELECT id FROM job_items WHERE job_id=? AND status='running'", (job_id,))
        with self._lock:
            for r in running:
                ev = self._item_cancels.get(int(r["id"]))
                if ev:
                    ev.set()
        self.db.execute(
            "UPDATE job_items SET status='cancelled' WHERE job_id=? AND status IN ('queued', 'running', 'needs_action')",
            (job_id,),
        )
        self._log(job_id, None, "warning", "Job cancelled.")
        job = self.get_job(job_id)
        self.bus.publish("job", job)
        return job

    # ---- Estado de plataformas (cooldown / pausa anti-bloqueio) ------------
    def platform_states(self) -> list[dict[str, Any]]:
        saved = {r["platform"]: r for r in self.db.query("SELECT * FROM platform_state")}
        now_ts = time.time()
        out = []
        for key, cfg in self.platforms.platforms.items():
            st = saved.get(key, {})
            cd = max(0.0, float(st.get("cooldown_until") or 0.0) - now_ts)
            out.append({
                "platform": key,
                **cfg,
                "paused": bool(st.get("paused", 0)),
                "cooldown_remaining_s": round(cd, 1),
                "reason": st.get("reason"),
                "consecutive_errors": int(st.get("consecutive_errors") or 0),
                "busy": key in self._busy_platforms,
            })
        return out

    def set_platform_paused(self, platform: str, paused: bool, reason: str | None = None) -> None:
        self.db.execute(
            """
            INSERT INTO platform_state(platform, paused, cooldown_until, reason, consecutive_errors, updated_at)
            VALUES (?, ?, 0, ?, 0, ?)
            ON CONFLICT(platform) DO UPDATE SET
              paused=excluded.paused,
              cooldown_until=CASE WHEN excluded.paused=0 THEN 0 ELSE platform_state.cooldown_until END,
              reason=excluded.reason,
              updated_at=excluded.updated_at
            """,
            (platform, 1 if paused else 0, reason, now_iso()),
        )
        if not paused:
            self.alerts.resolve_platform(platform)
            self._wake.set()
        self.bus.publish("platforms", self.platform_states())

    def _set_platform_cooldown(self, platform: str, seconds: float, reason: str) -> None:
        until = time.time() + seconds
        self.db.execute(
            """
            INSERT INTO platform_state(platform, paused, cooldown_until, reason, consecutive_errors, updated_at)
            VALUES (?, 0, ?, ?, 1, ?)
            ON CONFLICT(platform) DO UPDATE SET
              cooldown_until=excluded.cooldown_until,
              reason=excluded.reason,
              consecutive_errors=platform_state.consecutive_errors + 1,
              updated_at=excluded.updated_at
            """,
            (platform, until, reason, now_iso()),
        )
        self.bus.publish("platforms", self.platform_states())

    # ---- Loop de agendamento -----------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            dispatched = self._try_dispatch()
            if not dispatched:
                self._wake.wait(timeout=1.0)
                self._wake.clear()

    def _try_dispatch(self) -> bool:
        max_parallel = int(self.settings.get("jobs.max_parallel_items", 3) or 3)
        with self._lock:
            if self._active_workers >= max_parallel:
                return False
            busy = set(self._busy_platforms)

        now_ts = time.time()
        blocked = {
            r["platform"]
            for r in self.db.query(
                "SELECT platform FROM platform_state WHERE paused=1 OR cooldown_until > ?", (now_ts,)
            )
        }
        excluded_platforms = busy | blocked

        candidates = self.db.query(
            """
            SELECT ji.* FROM job_items ji
            JOIN jobs j ON j.id = ji.job_id
            WHERE j.status IN ('queued', 'running')
              AND ji.status = 'queued'
              AND ji.next_attempt_at <= ?
            ORDER BY j.created_at ASC, ji.seq ASC
            LIMIT 30
            """,
            (now_ts,),
        )
        chosen: dict[str, Any] | None = None
        for cand in candidates:
            if cand["platform"] not in excluded_platforms:
                chosen = cand
                break
        if not chosen:
            return False

        item_id = int(chosen["id"])
        platform = str(chosen["platform"])
        job_id = str(chosen["job_id"])
        cancel_ev = threading.Event()

        with self._lock:
            if platform in self._busy_platforms or self._active_workers >= max_parallel:
                return False
            self._busy_platforms.add(platform)
            self._item_cancels[item_id] = cancel_ev
            self._active_workers += 1

        self.db.execute(
            "UPDATE job_items SET status='running', started_at=?, attempts=attempts+1 WHERE id=?",
            (now_iso(), item_id),
        )
        self.db.execute(
            "UPDATE jobs SET status='running', started_at=COALESCE(started_at, ?), updated_at=? WHERE id=?",
            (now_iso(), now_iso(), job_id),
        )
        self.bus.publish("job", self.get_job(job_id))

        t = threading.Thread(
            target=self._run_worker, args=(chosen, cancel_ev), name=f"worker-{platform}-{item_id}", daemon=True
        )
        t.start()
        return True

    def _run_worker(self, item: dict[str, Any], cancel_ev: threading.Event) -> None:
        item_id = int(item["id"])
        job_id = str(item["job_id"])
        platform = str(item["platform"])
        pcfg = self.platforms.get(platform)
        opts = jload(item.get("options_json"), {})
        max_retries = int(opts.get("max_retries") or self.settings.get("jobs.default_max_retries", 3))

        tried_creds: set[int] = set()
        try:
            result = self._execute_with_credential_fallback(item, pcfg, opts, cancel_ev, tried_creds)
            if cancel_ev.is_set():
                # Pausa ou cancelamento já ajustou o status
                self._recompute_job(job_id)
                return

            if result.ok:
                # Reconcile final exact count (replacing live incremental progress ticks)
                base_dl = int(item.get("downloaded") or 0)
                base_sk = int(item.get("skipped") or 0)
                self.db.execute(
                    """
                    UPDATE job_items
                    SET status='done', downloaded=?, skipped=?,
                        error_kind=NULL, last_error=NULL, finished_at=?
                    WHERE id=?
                    """,
                    (base_dl + result.downloaded, base_sk + result.skipped, now_iso(), item_id),
                )
                self.db.execute(
                    "UPDATE platform_state SET consecutive_errors=0, reason=NULL, updated_at=? WHERE platform=?",
                    (now_iso(), platform),
                )
            else:
                base_dl = int(item.get("downloaded") or 0)
                base_sk = int(item.get("skipped") or 0)
                self.db.execute(
                    "UPDATE job_items SET downloaded=?, skipped=? WHERE id=?",
                    (base_dl, base_sk, item_id),
                )
                self._handle_item_failure(item, pcfg, result, max_retries)

            self._recompute_job(job_id)

            # Intervalo aleatório anti-bloqueio entre itens da mesma plataforma
            override_req = opts.get("sleep_request")
            if isinstance(override_req, list) and len(override_req) == 2:
                sleep_item = [max(0.0, float(override_req[0])), max(0.0, float(override_req[1]))]
            else:
                sleep_item = pcfg.get("sleep_item") or [2.0, 5.0]
            delay = random.uniform(float(sleep_item[0]), float(sleep_item[1]))
            end = time.time() + delay
            while time.time() < end and not self._stop.is_set():
                time.sleep(0.25)
        finally:
            with self._lock:
                self._busy_platforms.discard(platform)
                self._item_cancels.pop(item_id, None)
                self._active_workers = max(0, self._active_workers - 1)
            self._wake.set()

    def _execute_with_credential_fallback(
        self,
        item: dict[str, Any],
        pcfg: dict[str, Any],
        opts: dict[str, Any],
        cancel_ev: threading.Event,
        tried_creds: set[int],
    ) -> RunResult:
        job_id = str(item["job_id"])
        item_id = int(item["id"])
        platform = str(item["platform"])
        engine = str(item["engine"])

        while not cancel_ev.is_set():
            cands = self.credentials.candidates_for_platform(platform, exclude_ids=tried_creds)
            cred = cands[0] if cands else None
            if cred:
                tried_creds.add(int(cred["id"]))
                self.credentials.mark_used(int(cred["id"]))
                self.db.execute("UPDATE job_items SET credential_id=? WHERE id=?", (int(cred["id"]), item_id))

            if engine == "booru":
                runner = run_booru_item
            elif engine == "huggingface":
                runner = run_huggingface_item
            elif engine == "playwright-firefox":
                runner = run_playwright_firefox_item
            else:
                runner = run_gallery_dl_item

            live_state = {"dl": 0, "sk": 0, "last_pub": 0.0}
            base_dl = int(item.get("downloaded") or 0)
            base_sk = int(item.get("skipped") or 0)

            def _progress_cb(dl_delta: int = 0, sk_delta: int = 0) -> None:
                if dl_delta <= 0 and sk_delta <= 0:
                    return
                live_state["dl"] += max(0, int(dl_delta))
                live_state["sk"] += max(0, int(sk_delta))
                now_t = time.monotonic()
                if now_t - live_state["last_pub"] < 0.35:
                    return
                live_state["last_pub"] = now_t
                self.db.execute(
                    "UPDATE job_items SET downloaded=?, skipped=? WHERE id=?",
                    (base_dl + live_state["dl"], base_sk + live_state["sk"], item_id),
                )
                self._recompute_job(job_id)

            kwargs: dict[str, Any] = {
                "ws": self.ws,
                "settings": self.settings,
                "ingestor": self.ingestor,
                "job_id": job_id,
                "item": item,
                "platform_cfg": pcfg,
                "credential": cred,
                "options": opts,
                "cancel_event": cancel_ev,
                "log_cb": lambda lvl, msg: self._log(job_id, item_id, lvl, msg),
                "progress_cb": _progress_cb,
            }
            if engine == "booru":
                kwargs["db"] = self.db

            res = runner(**kwargs)
            if res.ok or cancel_ev.is_set() or not res.diagnosis:
                return res

            # Se falhou por credencial expirada/inválida e há outra credencial configurada, rotaciona!
            if res.diagnosis.rotate_credential and cred is not None:
                self._log(
                    job_id, item_id, "warning",
                    f"Credential '{cred['name']}' rejected ({res.diagnosis.kind}); trying next profile...",
                )
                self.credentials.mark_failed_auth(int(cred["id"]), res.diagnosis.summary)
                remaining = self.credentials.candidates_for_platform(platform, exclude_ids=tried_creds)
                if remaining:
                    continue
            return res

        return RunResult(ok=False, downloaded=0, duplicates=0, skipped=0)

    def _handle_item_failure(
        self, item: dict[str, Any], pcfg: dict[str, Any], res: RunResult, max_retries: int
    ) -> None:
        item_id = int(item["id"])
        job_id = str(item["job_id"])
        platform = str(item["platform"])
        diag = res.diagnosis
        assert diag is not None
        cur_row = self.db.one("SELECT attempts FROM job_items WHERE id=?", (item_id,)) or {"attempts": 1}
        attempts = int(cur_row["attempts"])

        self._log(job_id, item_id, "error", diag.summary)

        if diag.kind == "captcha" or diag.pause_platform:
            self.set_platform_paused(platform, True, reason=diag.summary)
            self.db.execute(
                "UPDATE job_items SET status='needs_action', downloaded=downloaded+?, error_kind=?, last_error=? WHERE id=?",
                (res.downloaded, diag.kind, diag.summary, item_id),
            )
            self.alerts.raise_(
                "captcha_or_checkpoint", diag.summary, level="action",
                platform=platform, job_id=job_id, item_id=item_id,
            )
            return

        if diag.kind == "auth":
            self.db.execute(
                "UPDATE job_items SET status='needs_action', downloaded=downloaded+?, error_kind='auth', last_error=? WHERE id=?",
                (res.downloaded, diag.summary, item_id),
            )
            self.alerts.raise_(
                "auth_required",
                f"[{pcfg.get('label', platform)}] Login/cookies required or expired. "
                f"Add or update cookies in the Cookies tab and resume the job. ({diag.summary})",
                level="action", platform=platform, job_id=job_id, item_id=item_id,
            )
            return

        if diag.kind == "rate_limit":
            cd_range = pcfg.get("cooldown_429_s") or [120, 300]
            cd = random.uniform(float(cd_range[0]), float(cd_range[1]))
            self._set_platform_cooldown(platform, cd, diag.summary)
            self.alerts.raise_(
                "rate_limit",
                f"[{pcfg.get('label', platform)}] Rate-limited (429): waiting {int(cd)}s cooldown.",
                level="warning", platform=platform, job_id=job_id, item_id=item_id,
            )
            if attempts < max_retries + 2:
                self.db.execute(
                    "UPDATE job_items SET status='queued', downloaded=downloaded+?, next_attempt_at=?, error_kind='rate_limit', last_error=? WHERE id=?",
                    (res.downloaded, time.time() + cd, diag.summary, item_id),
                )
                return

        if diag.retryable and attempts < max_retries:
            backoff = min(180.0, (2 ** attempts) * random.uniform(3.0, 7.0))
            self.db.execute(
                "UPDATE job_items SET status='queued', downloaded=downloaded+?, next_attempt_at=?, error_kind=?, last_error=? WHERE id=?",
                (res.downloaded, time.time() + backoff, diag.kind, diag.summary, item_id),
            )
            return

        self.db.execute(
            "UPDATE job_items SET status='failed', downloaded=downloaded+?, error_kind=?, last_error=?, finished_at=? WHERE id=?",
            (res.downloaded, diag.kind, diag.summary, now_iso(), item_id),
        )
        if diag.kind == "forbidden":
            self.alerts.raise_(
                "forbidden",
                f"[{pcfg.get('label', platform)}] Access blocked (403): {diag.summary}",
                level="error", platform=platform, job_id=job_id, item_id=item_id,
            )

    def _recompute_job(self, job_id: str) -> None:
        rows = self.db.query("SELECT status, downloaded FROM job_items WHERE job_id=?", (job_id,))
        job_row = self.db.one("SELECT status FROM jobs WHERE id=?", (job_id,))
        if not job_row:
            return
        total = len(rows)
        done = sum(1 for r in rows if r["status"] == "done")
        failed = sum(1 for r in rows if r["status"] == "failed")
        needs_action = sum(1 for r in rows if r["status"] == "needs_action")
        active = sum(1 for r in rows if r["status"] in ("queued", "running", "waiting"))
        downloaded = sum(int(r["downloaded"] or 0) for r in rows)

        cur_status = job_row["status"]
        finished_at = None
        if cur_status in ("paused", "cancelled"):
            new_status = cur_status
        elif active > 0:
            new_status = "running" if any(r["status"] == "running" for r in rows) else "queued"
        elif needs_action > 0:
            new_status = "needs_action"
        elif failed > 0 and done == 0:
            new_status = "failed"
            finished_at = now_iso()
        else:
            new_status = "completed"
            finished_at = now_iso()

        self.db.execute(
            """
            UPDATE jobs
            SET total=?, done=?, failed=?, downloaded=?, status=?,
                finished_at=COALESCE(?, finished_at), updated_at=?
            WHERE id=?
            """,
            (total, done, failed, downloaded, new_status, finished_at, now_iso(), job_id),
        )
        self.bus.publish("job", self.get_job(job_id))

    def _log(self, job_id: str, item_id: int | None, level: str, message: str) -> None:
        ts = now_iso()
        self.db.execute(
            "INSERT INTO job_logs(job_id, item_id, ts, level, message) VALUES (?,?,?,?,?)",
            (job_id, item_id, ts, level, message[:1000]),
        )
        self.bus.publish("job_log", {"job_id": job_id, "item_id": item_id, "ts": ts, "level": level, "message": message})
