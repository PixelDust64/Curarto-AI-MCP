"""Executor isolado em subprocesso para o pacote Python `gallery-dl`
(upstream ativo: https://codeberg.org/mikf/gallery-dl).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from ..ingest import Ingestor
from ..workspace import Workspace
from .block_detector import FailureDiagnosis, diagnose_output


@dataclass
class RunResult:
    ok: bool
    downloaded: int
    duplicates: int
    skipped: int
    diagnosis: FailureDiagnosis | None = None


def run_gallery_dl_item(
    *,
    ws: Workspace,
    settings: Settings,
    ingestor: Ingestor,
    job_id: str,
    item: dict[str, Any],
    platform_cfg: dict[str, Any],
    credential: dict[str, Any] | None,
    options: dict[str, Any],
    cancel_event: threading.Event,
    log_cb: Callable[[str, str], None],
    progress_cb: Callable[[int, int], None] | None = None,
) -> RunResult:
    item_id = int(item["id"])
    platform = str(item["platform"])
    url = str(item["normalized_url"])

    # Para perfis do X sem sub-aba explícita, opcionalmente focar em /media (menos ruído textual)
    if platform == "x" and item.get("kind") == "profile" and options.get("x_media_only", True):
        if url.rstrip("/").count("/") == 3:
            url = url.rstrip("/") + "/media"

    staging_dir = ws.job_dir("sandbox", job_id) / f"item_{item_id}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    captures_dir = ws.job_dir("captures", job_id)
    log_file = captures_dir / f"item_{item_id}.log"

    use_archive = bool(options.get("use_archive", True))
    archive_path = ws.p("archives", f"gallery_dl_{platform}.sqlite3")

    override_req = options.get("sleep_request")
    if isinstance(override_req, list) and len(override_req) == 2:
        sleep_req: Any = [max(0.0, float(override_req[0])), max(0.0, float(override_req[1]))]
        sleep_dl: Any = [0.0, 0.0] if sleep_req == [0.0, 0.0] else [round(sleep_req[0] * 0.5, 2), round(sleep_req[1] * 0.6, 2)]
    else:
        sleep_req = platform_cfg.get("sleep_request") or [1.5, 4.0]
        sleep_dl = platform_cfg.get("sleep_download") or [0.8, 2.0]

    if sleep_req == [0.0, 0.0]:
        sleep_req = 0
        sleep_dl = 0

    cooldown_429 = (platform_cfg.get("cooldown_429_s") or [120, 300])[0]

    extractor_cfg: dict[str, Any] = {
        "base-directory": str(staging_dir),
        "directory": ["{category}", "{author[name]|user[name]|username|uploader|subcategory|id}"],
        "sleep-request": sleep_req,
        "sleep": sleep_dl,
        "sleep-429": cooldown_429,
        "retries": 2,
        "timeout": 30.0,
        "postprocessors": [{"name": "metadata", "mode": "json"}],
    }
    if use_archive:
        extractor_cfg["archive"] = str(archive_path)

    # Credenciais
    cli_extra: list[str] = []
    if credential:
        cdata = credential.get("data") or {}
        ctype = credential.get("type")
        if ctype == "cookies_file" and cdata.get("cookie_file"):
            extractor_cfg["cookies"] = cdata["cookie_file"]
        elif ctype == "cookies_browser" and cdata.get("browser"):
            spec = cdata["browser"] + (f":{cdata['profile']}" if cdata.get("profile") else "")
            cli_extra.extend(["--cookies-from-browser", spec])
        elif ctype == "api_key" and cdata.get("api_key"):
            ext_key = platform_cfg.get("extractor_key") or platform
            extractor_cfg[ext_key] = {
                "username": cdata.get("username") or cdata.get("user_id") or "",
                "api-key": cdata["api_key"],
            }

    max_items = int(options.get("max_items") or 0)
    if max_items > 0:
        cli_extra.extend(["--range", f"1-{max_items}"])

    if platform == "pawchive" and item.get("kind") in ("profile", "search"):
        from urllib.parse import parse_qs, urlparse
        qs = parse_qs(urlparse(url).query)
        start_o = (qs.get("o") or ["0"])[0]
        range_note = f"max_items={max_items} (set 0 for all pages)" if max_items > 0 else "all pages (unlimited)"
        log_cb("info", f"[gallery-dl:pawchive] Pager-aware API crawl starting at offset o={start_o} ({range_note}).")

    cfg_path = ws.p("config", "gallery-dl", f"job_{job_id}_item_{item_id}.json")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps({"extractor": extractor_cfg}, indent=2, ensure_ascii=False), encoding="utf-8")

    cmd = [
        sys.executable, "-m", "gallery_dl",
        "--no-colors",
        "--config", str(cfg_path),
        *cli_extra,
        url,
    ]
    log_cb("info", f"[gallery-dl] Starting {platform}:{item.get('kind')} -> {url}")

    output_lines: list[str] = []
    skipped = 0
    live_dl = 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def _reader() -> None:
        nonlocal skipped, live_dl
        assert proc.stdout is not None
        last_log_t = 0.0
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(f"$ {' '.join(cmd)}\n")
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                lf.write(line + "\n")
                lf.flush()
                if not line:
                    continue
                output_lines.append(line)
                low = line.lower()
                if line.startswith("# "):
                    skipped += 1
                    if progress_cb:
                        progress_cb(0, 1)
                elif "[error]" in low or "[warning]" in low:
                    log_cb("warning", line)
                elif not line.startswith("["):
                    live_dl += 1
                    if progress_cb:
                        progress_cb(1, 0)
                    now_t = time.monotonic()
                    if live_dl <= 3 or live_dl % 10 == 0 or (now_t - last_log_t) >= 2.0:
                        last_log_t = now_t
                        log_cb("info", f"[gallery-dl] Downloading #{live_dl}: {Path(line).name}")

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    while proc.poll() is None:
        if cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        time.sleep(0.2)

    reader_thread.join(timeout=5)
    rc = proc.returncode if proc.returncode is not None else -1

    # Sempre ingere qualquer mídia já baixada antes de avaliar falha parcial
    ing = ingestor.ingest_staging_dir(
        staging_dir,
        platform=platform,
        source_url=url,
        job_id=job_id,
        item_id=item_id,
        fallback_author=str(item.get("identifier") or "").lstrip("@"),
        image_options=options.get("image_optimization"),
    )

    if cancel_event.is_set():
        return RunResult(ok=False, downloaded=ing["new_assets"], duplicates=ing["duplicate_assets"], skipped=skipped)

    joined = "\n".join(output_lines)
    # Alguns extratores do gallery-dl imprimem [error] e saem com código 0 ou != 0
    has_error_line = any("[error]" in ln.lower() for ln in output_lines)
    if rc == 0 and not has_error_line:
        opt_note = (
            f" (optimized {ing['optimized']}, saved {ing['saved_bytes'] / (1024 * 1024):.2f} MB)"
            if ing.get("optimized")
            else ""
        )
        limit_note = ""
        if max_items > 0 and (live_dl + skipped) >= max_items:
            limit_note = f" — stopped at max_items={max_items} limit (set 0 for all pages)"
        log_cb(
            "info",
            f"[gallery-dl] Completed: +{ing['new_assets']} new, "
            f"{ing['duplicate_assets']} duplicates, {skipped} archived{opt_note}{limit_note}.",
        )
        return RunResult(ok=True, downloaded=ing["new_assets"], duplicates=ing["duplicate_assets"], skipped=skipped)

    diag = diagnose_output(joined, returncode=rc)
    # Se baixou arquivos e só teve 404 pontual em sub-recurso, considera sucesso parcial
    if ing["new_assets"] > 0 and diag.kind == "not_found":
        return RunResult(ok=True, downloaded=ing["new_assets"], duplicates=ing["duplicate_assets"], skipped=skipped)
    return RunResult(
        ok=False,
        downloaded=ing["new_assets"],
        duplicates=ing["duplicate_assets"],
        skipped=skipped,
        diagnosis=diag,
    )
