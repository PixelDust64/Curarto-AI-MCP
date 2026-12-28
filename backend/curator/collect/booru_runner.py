"""Adaptador nativo para os 9 provedores Booru / JSON compatíveis com o Dataset-Curation-Tool:
e621, e926, Danbooru, Gelbooru, Safebooru, Rule34, Konachan, Yande.re e Generic JSON.
"""
from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import httpx

from ..config import Settings
from ..db import Database, now_iso
from ..ingest import Ingestor, safe_segment
from ..workspace import Workspace
from .block_detector import FailureDiagnosis, diagnose_output
from .gallery_dl_runner import RunResult
from .platforms import BOORU_SOURCES


def _nested_get(obj: Any, dotted: str | None) -> Any:
    if not dotted:
        return None
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _extract_booru_tags(post: dict[str, Any], mode: str) -> tuple[list[str], str | None]:
    """Retorna (lista_de_tags, autor_ou_artista)."""
    artist: str | None = None
    if mode == "dict_categories" and isinstance(post.get("tags"), dict):
        tdict = post["tags"]
        artists = tdict.get("artist") or []
        if artists:
            artist = str(artists[0])
        ordered: list[str] = []
        for cat in ("artist", "copyright", "character", "species", "general", "meta", "lore"):
            for t in tdict.get(cat) or []:
                ordered.append(str(t))
        return ordered, artist
    if mode == "danbooru_strings":
        artist_str = str(post.get("tag_string_artist") or "").strip()
        if artist_str:
            artist = artist_str.split()[0]
        raw = str(post.get("tag_string") or "")
        return [t for t in raw.split() if t], artist
    raw = str(post.get("tags") or "")
    return [t for t in raw.replace(",", " ").split() if t], str(post.get("owner") or "") or None


def _sleep_cancelable(seconds: float, cancel_event: threading.Event) -> bool:
    end = time.time() + max(0.0, seconds)
    while time.time() < end:
        if cancel_event.is_set():
            return False
        time.sleep(min(0.2, end - time.time()))
    return not cancel_event.is_set()


def _parse_query_tags(url: str, identifier: str) -> str:
    if url.lower().startswith("booru://"):
        _, _, rest = url[len("booru://"):].partition("/")
        return rest.replace("+", " ").strip()
    qs = parse_qs(urlparse(url).query)
    tags = (qs.get("tags") or [""])[0].strip()
    if tags:
        return tags
    return "" if identifier == "*" else identifier


def run_booru_item(
    *,
    ws: Workspace,
    settings: Settings,
    db: Database,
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
    source_key = str(item["platform"])
    bcfg = dict(BOORU_SOURCES.get(source_key) or BOORU_SOURCES["generic-json"])

    # Permite sobrescrever em generic-json
    api_url = str(options.get("api_url") or bcfg.get("api_url") or "").strip()
    if not api_url:
        return RunResult(
            ok=False, downloaded=0, duplicates=0, skipped=0,
            diagnosis=FailureDiagnosis("not_found", False, False, False, "Missing api_url for generic-json"),
        )
    results_key = options.get("results_key", bcfg.get("results_key"))
    file_url_path = str(options.get("file_url_path") or bcfg.get("file_url_path") or "file_url")

    tags_query = str(options.get("tags") or _parse_query_tags(item["normalized_url"], item.get("identifier") or "")).strip()
    max_items = int(options.get("max_items") if options.get("max_items") is not None else (platform_cfg.get("default_max_items") or 100))
    use_archive = bool(options.get("use_archive", True))

    override_req = options.get("sleep_request")
    if isinstance(override_req, list) and len(override_req) == 2:
        sleep_req = [max(0.0, float(override_req[0])), max(0.0, float(override_req[1]))]
        sleep_dl = [0.0, 0.0] if sleep_req == [0.0, 0.0] else [round(sleep_req[0] * 0.4, 2), round(sleep_req[1] * 0.5, 2)]
    else:
        sleep_req = platform_cfg.get("sleep_request") or [1.1, 2.2]
        sleep_dl = platform_cfg.get("sleep_download") or [0.4, 1.2]
    ua = str(settings.get("collect.user_agent") or "curator/0.1 (local dataset tool)")

    headers = {"User-Agent": ua, "Accept": "application/json"}
    auth: httpx.Auth | tuple[str, str] | None = None
    extra_params: dict[str, Any] = {}

    if credential and credential.get("type") == "api_key":
        cdata = credential.get("data") or {}
        style = bcfg.get("auth_style")
        if style == "basic_login_apikey" and cdata.get("username") and cdata.get("api_key"):
            auth = (str(cdata["username"]), str(cdata["api_key"]))
        elif style == "query_userid_apikey" and cdata.get("api_key"):
            extra_params["api_key"] = cdata["api_key"]
            if cdata.get("user_id") or cdata.get("username"):
                extra_params["user_id"] = cdata.get("user_id") or cdata.get("username")
        elif cdata.get("api_key"):
            headers["Authorization"] = f"Bearer {cdata['api_key']}"

    staging_dir = ws.job_dir("sandbox", job_id) / f"item_{item_id}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    captures_log = ws.job_dir("captures", job_id) / f"item_{item_id}.log"

    total_new = 0
    total_dup = 0
    total_skipped = 0
    total_opt = 0
    total_saved_bytes = 0
    collected = 0
    page = 0 if bcfg.get("page_zero_based") else 1
    per_page = min(int(bcfg.get("max_limit", 100)), max(1, max_items))

    log_cb("info", f"[{bcfg['label']}] Searching tags='{tags_query or '*'}' (limit={max_items})")

    with httpx.Client(headers=headers, auth=auth, follow_redirects=True, timeout=30.0) as client:
        while collected < max_items and not cancel_event.is_set():
            params: dict[str, Any] = {
                bcfg["limit_param"]: min(per_page, max_items - collected),
                bcfg["page_param"]: page,
                **extra_params,
            }
            if tags_query:
                params[bcfg["tags_param"]] = tags_query

            try:
                resp = client.get(api_url, params=params)
            except Exception as exc:
                diag = diagnose_output(str(exc), returncode=1)
                return RunResult(False, total_new, total_dup, total_skipped, diag)

            if resp.status_code >= 400:
                snippet = f"HTTP {resp.status_code}: {resp.text[:500]}"
                captures_log.write_text(snippet, encoding="utf-8")
                diag = diagnose_output(snippet, returncode=resp.status_code)
                return RunResult(False, total_new, total_dup, total_skipped, diag)

            try:
                payload = resp.json()
            except Exception:
                # Gelbooru/Rule34 podem retornar corpo vazio no fim das páginas
                if not resp.text.strip():
                    break
                snippet = f"Non-JSON response ({resp.status_code}): {resp.text[:400]}"
                captures_log.write_text(snippet, encoding="utf-8")
                return RunResult(False, total_new, total_dup, total_skipped, diagnose_output(snippet))

            posts = payload.get(results_key) if (results_key and isinstance(payload, dict)) else payload
            if not posts or not isinstance(posts, list):
                break

            page_dir = staging_dir / f"p_{page}"
            page_dir.mkdir(parents=True, exist_ok=True)
            page_files = 0

            for post in posts:
                if cancel_event.is_set() or collected >= max_items:
                    break
                if not isinstance(post, dict):
                    continue
                post_id = str(post.get("id") or "")
                if use_archive and post_id:
                    seen = db.one("SELECT 1 FROM booru_archive WHERE platform=? AND post_id=?", (source_key, post_id))
                    if seen:
                        total_skipped += 1
                        continue

                furl = _nested_get(post, file_url_path) or _nested_get(post, bcfg.get("fallback_url_path"))
                if not furl or not str(furl).startswith("http"):
                    continue
                ext = Path(urlparse(str(furl)).path).suffix or ".jpg"
                tags_list, artist = _extract_booru_tags(post, bcfg["tags_mode"])
                stem = f"{source_key}_{safe_segment(post_id, 'post')}"
                media_file = page_dir / f"{stem}{ext}"

                if not _sleep_cancelable(random.uniform(*sleep_dl), cancel_event):
                    break
                try:
                    mresp = client.get(str(furl))
                    if mresp.status_code >= 400:
                        continue
                    media_file.write_bytes(mresp.content)
                except Exception:
                    continue

                if tags_list:
                    media_file.with_suffix(".txt").write_text(", ".join(tags_list), encoding="utf-8")
                meta_out = {
                    "id": post_id,
                    "artist": artist or "unknown",
                    "tags": tags_list,
                    "rating": post.get("rating"),
                    "score": post.get("score"),
                    "source": post.get("source") or post.get("sources"),
                    "created_at": post.get("created_at"),
                    "post_url": f"https://{bcfg['site_hosts'][0]}/posts/{post_id}" if bcfg.get("site_hosts") and post_id else item["normalized_url"],
                }
                Path(str(media_file) + ".json").write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")

                if use_archive and post_id:
                    db.execute(
                        "INSERT OR IGNORE INTO booru_archive(platform, post_id, created_at) VALUES (?,?,?)",
                        (source_key, post_id, now_iso()),
                    )
                collected += 1
                page_files += 1

            if page_files > 0:
                ing = ingestor.ingest_staging_dir(
                    page_dir, platform=source_key, source_url=item["normalized_url"],
                    job_id=job_id, item_id=item_id,
                    image_options=options.get("image_optimization"),
                )
                total_new += ing["new_assets"]
                total_dup += ing["duplicate_assets"]
                total_opt += ing.get("optimized", 0)
                total_saved_bytes += ing.get("saved_bytes", 0)
                if progress_cb and ing["new_assets"] > 0:
                    progress_cb(ing["new_assets"], 0)
                log_cb(
                    "info",
                    f"[{bcfg['label']}] Page {page}: +{ing['new_assets']} new ({total_new} total)...",
                )

            if len(posts) < min(per_page, max_items):
                break
            page += 1
            if not _sleep_cancelable(random.uniform(*sleep_req), cancel_event):
                break

    if cancel_event.is_set():
        return RunResult(False, total_new, total_dup, total_skipped)

    opt_note = (
        f" (optimized {total_opt}, saved {total_saved_bytes / (1024 * 1024):.2f} MB)"
        if total_opt
        else ""
    )
    log_cb("info", f"[{bcfg['label']}] Completed: +{total_new} new, {total_dup} duplicates, {total_skipped} archived{opt_note}.")
    return RunResult(True, total_new, total_dup, total_skipped)
