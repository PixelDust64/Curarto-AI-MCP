"""Playwright (Firefox) browser-based scraping engine for JS-rendered sites.

Complements `gallery-dl` and native `booru` adapters as a third engine
(`engine = "playwright-firefox"`).

Safety rules:
- NEVER attempts to solve or bypass CAPTCHAs, Cloudflare Turnstile, or login walls.
- When a challenge or auth gate is detected, stops immediately and returns a
  FailureDiagnosis so JobManager pauses or escalates to the user.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import httpx

from ..config import Settings
from ..ingest import Ingestor, safe_segment
from ..workspace import Workspace
from .block_detector import FailureDiagnosis, diagnose_output
from .gallery_dl_runner import RunResult

NOISE_URL_PATTERNS = re.compile(
    r"(profile_images|avatar|emoji|twemoji|favicon|sprite|badge|logo|icon|banner_small|"
    r"1x1|pixel\.gif|doubleclick|googlesyndication|analytics|/static/images/|placeholder)",
    re.I,
)

LOGIN_WALL_URL_PATTERNS = re.compile(
    r"(/login|/i/flow/login|/i/jf/onboarding|/accounts/login|/signin|/sign_in|/auth/|redirect_after_login)",
    re.I,
)

MEDIA_CONTENT_TYPES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
}


def parse_netscape_cookies_for_playwright(cookie_file: Path) -> list[dict[str, Any]]:
    """Convert a Netscape cookies.txt file into Playwright BrowserContext cookies."""
    if not cookie_file.exists():
        return []
    out: list[dict[str, Any]] = []
    for raw in cookie_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        http_only = False
        if line.startswith("#HttpOnly_"):
            http_only = True
            line = line[len("#HttpOnly_"):]
        elif line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        domain, _, path, secure, expires, name, value = parts[:7]
        if not name or not domain:
            continue
        cookie: dict[str, Any] = {
            "name": name,
            "value": value,
            "domain": domain,
            "path": path or "/",
            "httpOnly": http_only,
            "secure": secure.upper() == "TRUE",
        }
        try:
            exp_val = int(float(expires))
            if exp_val > 0:
                cookie["expires"] = exp_val
        except ValueError:
            pass
        out.append(cookie)
    return out


def upgrade_media_url(url: str) -> str:
    """Upgrade known CDN thumbnail URLs to their public full-resolution variants."""
    p = urlparse(url)
    host = (p.hostname or "").lower()

    # X / Twitter media CDN
    if host == "pbs.twimg.com" and "/media/" in p.path:
        qs = parse_qs(p.query)
        qs["name"] = ["orig"]
        if "format" not in qs:
            ext = Path(p.path).suffix.lstrip(".").lower()
            if ext in ("jpg", "png", "webp"):
                qs["format"] = [ext]
        return urlunparse((p.scheme, p.netloc, p.path, "", urlencode(qs, doseq=True), ""))

    # Bluesky CDN: upgrade feed_thumbnail -> feed_fullsize
    if host == "cdn.bsky.app" and "/img/feed_thumbnail/" in p.path:
        new_path = p.path.replace("/img/feed_thumbnail/", "/img/feed_fullsize/")
        return urlunparse((p.scheme, p.netloc, new_path, "", p.query, ""))

    # ArtStation CDN: upgrade smaller_square / medium -> large
    if host.endswith("artstation.com") and "/assets/images/" in p.path:
        new_path = re.sub(r"/(smaller_square|small|medium)/", "/large/", p.path)
        return urlunparse((p.scheme, p.netloc, new_path, "", p.query, ""))

    # Pexels CDN: drop tiny resize width params to get clean high-res photo
    if host == "images.pexels.com" and p.query:
        qs = parse_qs(p.query)
        qs.pop("w", None)
        qs.pop("h", None)
        qs.pop("dpr", None)
        qs["auto"] = ["compress"]
        qs["cs"] = ["tinysrgb"]
        qs["w"] = ["1600"]
        return urlunparse((p.scheme, p.netloc, p.path, "", urlencode(qs, doseq=True), ""))

    return url


def _is_candidate_media_url(url: str) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return False
    if NOISE_URL_PATTERNS.search(url):
        return False
    return True


def _ext_from_url_or_ct(url: str, content_type: str = "") -> str:
    ct_base = content_type.split(";", 1)[0].strip().lower()
    if ct_base in MEDIA_CONTENT_TYPES:
        return MEDIA_CONTENT_TYPES[ct_base]
    qs = parse_qs(urlparse(url).query)
    if qs.get("format"):
        fmt = qs["format"][0].lower()
        if fmt in ("jpg", "jpeg", "png", "webp", "gif", "mp4", "webm"):
            return "." + ("jpg" if fmt == "jpeg" else fmt)
    suf = Path(urlparse(url).path).suffix.lower()
    if suf in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".webm"):
        return ".jpg" if suf == ".jpeg" else suf
    return ".jpg"


def _sleep_cancelable(seconds: float, cancel_event: threading.Event | None) -> bool:
    end = time.time() + max(0.0, seconds)
    while time.time() < end:
        if cancel_event and cancel_event.is_set():
            return False
        time.sleep(min(0.2, end - time.time()))
    return not (cancel_event and cancel_event.is_set())


def probe_url_logged_out(
    url: str,
    *,
    max_scrolls: int = 2,
    timeout_ms: int = 25000,
) -> dict[str, Any]:
    """Run a clean anonymous (logged-out) Playwright Firefox probe on a URL.

    Returns HTTP status, final URL, page title, block/login diagnosis (if any),
    and the list of discovered high-res candidate media URLs.
    """
    from playwright.sync_api import sync_playwright  # type: ignore

    net_media: list[str] = []
    seen_net: set[str] = set()

    with sync_playwright() as pw:
        browser = pw.firefox.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1366, "height": 900},
            locale="en-US",
        )
        page = context.new_page()

        def on_response(resp) -> None:
            try:
                if resp.status != 200:
                    return
                ct = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if ct not in MEDIA_CONTENT_TYPES:
                    return
                cl = int(resp.headers.get("content-length") or 0)
                if cl and cl < 12_000:
                    return
                u = upgrade_media_url(resp.url)
                if _is_candidate_media_url(u) and u not in seen_net:
                    seen_net.add(u)
                    net_media.append(u)
            except Exception:
                pass

        page.on("response", on_response)

        status_code = 0
        try:
            resp = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            status_code = resp.status if resp else 0
            page.wait_for_timeout(2500)
        except Exception as exc:
            browser.close()
            return {
                "url": url,
                "ok": False,
                "status": status_code,
                "final_url": url,
                "title": "",
                "diagnosis": "navigation_error",
                "error": str(exc)[:220],
                "media_count": 0,
                "sample_media": [],
            }

        for _ in range(max_scrolls):
            try:
                page.evaluate("window.scrollBy(0, Math.floor(window.innerHeight * 0.9))")
                page.wait_for_timeout(1400)
            except Exception:
                break

        final_url = page.url
        title = ""
        body_snippet = ""
        dom_media: list[str] = []
        try:
            title = page.title() or ""
            body_snippet = (page.inner_text("body") or "")[:1500]
            dom_media = page.evaluate(
                """() => {
                    const out = [];
                    for (const img of document.querySelectorAll('img')) {
                        const w = img.naturalWidth || img.width || 0;
                        const h = img.naturalHeight || img.height || 0;
                        if (w >= 200 && h >= 200 && img.currentSrc) {
                            out.push(img.currentSrc);
                        }
                    }
                    for (const v of document.querySelectorAll('video')) {
                        if (v.currentSrc) out.push(v.currentSrc);
                        for (const s of v.querySelectorAll('source')) {
                            if (s.src) out.push(s.src);
                        }
                    }
                    return out;
                }"""
            )
        except Exception:
            pass

        browser.close()

    merged: list[str] = []
    seen_all: set[str] = set()
    for raw_u in [*dom_media, *net_media]:
        u = upgrade_media_url(raw_u)
        if _is_candidate_media_url(u) and u not in seen_all:
            seen_all.add(u)
            merged.append(u)

    # Evaluate block / login / challenge status
    diag_text = f"HTTP {status_code}\nURL: {final_url}\nTITLE: {title}\n{body_snippet[:600]}"
    diag = diagnose_output(diag_text, returncode=0 if status_code < 400 else status_code)
    block_kind: str | None = None
    if diag.kind in ("captcha", "rate_limit", "forbidden"):
        block_kind = diag.kind
    elif LOGIN_WALL_URL_PATTERNS.search(final_url) or (len(merged) == 0 and diag.kind == "auth"):
        block_kind = "login_wall"
    elif status_code >= 400:
        block_kind = f"http_{status_code}"

    return {
        "url": url,
        "ok": block_kind is None and len(merged) > 0,
        "status": status_code,
        "final_url": final_url,
        "title": title[:120],
        "diagnosis": block_kind or ("ok" if merged else "no_media_found"),
        "media_count": len(merged),
        "sample_media": merged[:5],
    }


def _extract_telegram_posts_js() -> str:
    """Browser-side extractor for Telegram public web preview (`t.me/s/<channel>` & `?embed=1`)."""
    return """() => {
        const channelTitleEl = document.querySelector('.tgme_channel_info_header_title, .tgme_page_title');
        const channelTitle = channelTitleEl ? (channelTitleEl.innerText || '').trim() : '';
        const posts = [];
        const nodes = document.querySelectorAll('.tgme_widget_message');
        for (const msg of nodes) {
            const dataPost = msg.getAttribute('data-post') || '';
            const [chan, postId] = dataPost.includes('/') ? dataPost.split('/', 2) : ['', dataPost];
            const authorEl = msg.querySelector('.tgme_widget_message_owner_name, .tgme_widget_message_author_name');
            const author = authorEl ? (authorEl.innerText || '').trim() : chan;
            const textEl = msg.querySelector('.tgme_widget_message_text');
            const text = textEl ? (textEl.innerText || '').trim() : '';
            const timeEl = msg.querySelector('.tgme_widget_message_date time');
            const date = timeEl ? (timeEl.getAttribute('datetime') || '') : '';
            const viewsEl = msg.querySelector('.tgme_widget_message_views');
            const views = viewsEl ? (viewsEl.innerText || '').trim() : '';

            const hashtags = [];
            if (textEl) {
                for (const a of textEl.querySelectorAll('a')) {
                    const t = (a.innerText || '').trim();
                    if (t.startsWith('#')) hashtags.push(t.slice(1));
                }
            }

            const media = [];
            const seen = new Set();
            for (const pw of msg.querySelectorAll('.tgme_widget_message_photo_wrap')) {
                const st = pw.getAttribute('style') || '';
                const m = st.match(/background-image\\s*:\\s*url\\(['"]?([^'")]+)['"]?\\)/i);
                if (m && m[1] && !seen.has(m[1])) {
                    seen.add(m[1]);
                    media.push({ url: m[1], kind: 'photo' });
                }
            }
            for (const v of msg.querySelectorAll('video.tgme_widget_message_video, video.tgme_widget_message_roundvideo, .tgme_widget_message_video_wrap video')) {
                const src = v.getAttribute('src') || v.currentSrc || '';
                if (src && src.startsWith('http') && !seen.has(src)) {
                    seen.add(src);
                    media.push({ url: src, kind: 'video' });
                }
            }

            posts.push({
                data_post: dataPost,
                channel: chan,
                post_id: postId,
                author: author,
                channel_title: channelTitle,
                text: text,
                date: date,
                views: views,
                hashtags: hashtags,
                post_url: dataPost ? ('https://t.me/' + dataPost) : window.location.href,
                media: media,
            });
        }
        return { channel_title: channelTitle, count: nodes.length, posts: posts };
    }"""


def _run_telegram_tme_item(
    *,
    ws: Workspace,
    ingestor: Ingestor,
    job_id: str,
    item: dict[str, Any],
    options: dict[str, Any],
    sleep_req: list[float],
    user_agent: str,
    pw_cookies: list[dict[str, Any]],
    staging_dir: Path,
    log_file: Path,
    use_archive: bool,
    archive_path: Path,
    archived: set[str],
    max_items: int,
    cancel_event: threading.Event,
    log_cb: Callable[[str, str], None],
    progress_cb: Callable[[int, int], None] | None = None,
) -> RunResult:
    """Dedicated Playwright Firefox extractor for Telegram `t.me` channels & posts.

    Extracts full post captions/text, hashtags, timestamps, post IDs, and high-res
    web photo/video URLs, paginating backward via `?before=<min_post_id>`.
    """
    from playwright.sync_api import sync_playwright  # type: ignore

    item_id = int(item["id"])
    url = str(item["normalized_url"])
    p = urlparse(url)
    parts = [seg for seg in (p.path or "").split("/") if seg]

    # Single post `https://t.me/<chan>/<id>` -> embed widget view has full `.tgme_widget_message` DOM
    single_post_mode = False
    channel_slug = "telegram"
    if len(parts) >= 2 and parts[0] != "s" and parts[1].isdigit():
        single_post_mode = True
        channel_slug = parts[0]
        target_url = f"https://t.me/{parts[0]}/{parts[1]}?embed=1&mode=tme"
    elif len(parts) >= 3 and parts[0] == "s" and parts[2].isdigit():
        single_post_mode = True
        channel_slug = parts[1]
        target_url = f"https://t.me/{parts[1]}/{parts[2]}?embed=1&mode=tme"
    elif len(parts) >= 2 and parts[0] == "s":
        channel_slug = parts[1]
        target_url = url
    else:
        target_url = url

    collected_media: list[tuple[dict[str, Any], dict[str, str], int]] = []
    seen_media_urls: set[str] = set()
    capture_lines: list[str] = [f"engine=playwright-firefox-telegram url={target_url}"]
    min_post_id: int | None = None
    max_pages = 1 if single_post_mode else max(1, min(30, (max_items // 8) + 3))
    status_code = 0
    final_url = target_url

    with sync_playwright() as pw:
        browser = pw.firefox.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1280, "height": 900},
            locale="en-US",
            user_agent=user_agent,
        )
        if pw_cookies:
            try:
                context.add_cookies(pw_cookies)
            except Exception:
                pass
        page = context.new_page()

        cur_url = target_url
        for page_idx in range(max_pages):
            if cancel_event.is_set() or (max_items > 0 and len(collected_media) >= max_items + len(archived)):
                break
            try:
                resp = page.goto(cur_url, wait_until="domcontentloaded", timeout=30000)
                status_code = resp.status if resp else 0
                page.wait_for_timeout(1800)
            except Exception as exc:
                capture_lines.append(f"goto_error={exc}")
                break

            final_url = page.url
            extracted = page.evaluate(_extract_telegram_posts_js())
            posts = (extracted or {}).get("posts") or []
            capture_lines.append(f"page={page_idx+1} url={cur_url} status={status_code} posts={len(posts)}")

            if not posts:
                break

            # Iterate newest-first on channel preview so max_items grabs the most recent media first
            ordered_posts = list(reversed(posts)) if not single_post_mode else posts
            page_ids: list[int] = []
            for post in ordered_posts:
                pid_str = str(post.get("post_id") or "")
                if pid_str.isdigit():
                    page_ids.append(int(pid_str))
                media_list = post.get("media") or []
                for m_idx, m_obj in enumerate(media_list, start=1):
                    murl = str(m_obj.get("url") or "")
                    if not murl.startswith("http") or murl in seen_media_urls:
                        continue
                    seen_media_urls.add(murl)
                    collected_media.append((post, m_obj, m_idx))

            if single_post_mode or not page_ids:
                break

            # Stop early if we already have enough unarchived candidates
            unarchived_ready = sum(1 for _, m, _ in collected_media if m["url"] not in archived)
            if max_items > 0 and unarchived_ready >= max_items:
                break

            oldest_id = min(page_ids)
            if min_post_id is not None and oldest_id >= min_post_id:
                break
            min_post_id = oldest_id
            if oldest_id <= 1:
                break

            cur_url = f"https://t.me/s/{channel_slug}?before={oldest_id}"
            delay_s = random.uniform(max(0.8, sleep_req[0]), max(1.5, sleep_req[1]))
            if not _sleep_cancelable(delay_s, cancel_event):
                break

        browser.close()

    log_file.write_text("\n".join(capture_lines) + "\n", encoding="utf-8")

    if cancel_event.is_set():
        return RunResult(ok=False, downloaded=0, duplicates=0, skipped=0)

    if not collected_media:
        return RunResult(
            ok=False,
            downloaded=0,
            duplicates=0,
            skipped=0,
            diagnosis=FailureDiagnosis(
                "auth",
                False,
                True,
                False,
                f"No public web preview media found at {final_url}. Private channels or channels with disabled web preview require an authenticated Telegram client.",
            ),
        )

    skipped = 0
    saved_urls: list[str] = []
    author_fallback = safe_segment(channel_slug.lstrip("@"), "telegram")
    headers = {"User-Agent": user_agent, "Referer": "https://t.me/"}

    with httpx.Client(headers=headers, follow_redirects=True, timeout=30.0) as client:
        for post, m_obj, m_idx in collected_media:
            if cancel_event.is_set() or (max_items > 0 and len(saved_urls) >= max_items):
                break
            murl = m_obj["url"]
            if use_archive and murl in archived:
                skipped += 1
                if progress_cb:
                    progress_cb(0, 1)
                continue
            try:
                r = client.get(murl)
                if r.status_code >= 400 or len(r.content) < 2_000:
                    continue
                ct = r.headers.get("content-type") or ""
                ext = _ext_from_url_or_ct(murl, ct)
                pid = safe_segment(str(post.get("post_id") or "post"), "post")
                chan = safe_segment(str(post.get("channel") or author_fallback), author_fallback)
                h = hashlib.sha1(murl.encode("utf-8")).hexdigest()[:10]
                fpath = staging_dir / f"telegram_{chan}_{pid}_{m_idx:02d}_{h}{ext}"
                fpath.write_bytes(r.content)
                meta = {
                    "engine": "playwright-firefox",
                    "platform": "telegram",
                    "author": post.get("channel") or post.get("author") or author_fallback,
                    "channel_title": post.get("channel_title") or "",
                    "post_id": post.get("post_id") or "",
                    "post_url": post.get("post_url") or final_url,
                    "date": post.get("date") or "",
                    "content": post.get("text") or "",
                    "hashtags": post.get("hashtags") or [],
                    "views": post.get("views") or "",
                    "media_url": murl,
                    "media_index": m_idx,
                }
                Path(str(fpath) + ".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                saved_urls.append(murl)
                if progress_cb:
                    progress_cb(1, 0)
                if len(saved_urls) <= 3 or len(saved_urls) % 10 == 0:
                    log_cb("info", f"[playwright-firefox:telegram] Downloaded #{len(saved_urls)}: {fpath.name}")
            except Exception:
                continue

    if use_archive and saved_urls:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with archive_path.open("a", encoding="utf-8") as af:
            for u in saved_urls:
                af.write(u + "\n")

    ing = ingestor.ingest_staging_dir(
        staging_dir,
        platform="telegram",
        source_url=url,
        job_id=job_id,
        item_id=item_id,
        fallback_author=author_fallback,
        image_options=options.get("image_optimization"),
    )
    opt_note = (
        f" (optimized {ing['optimized']}, saved {ing['saved_bytes'] / (1024 * 1024):.2f} MB)"
        if ing.get("optimized")
        else ""
    )
    log_cb(
        "info",
        f"[playwright-firefox:telegram] Completed: +{ing['new_assets']} new, "
        f"{ing['duplicate_assets']} duplicates, {skipped} archived{opt_note}.",
    )
    return RunResult(
        ok=True,
        downloaded=ing["new_assets"],
        duplicates=ing["duplicate_assets"],
        skipped=skipped,
    )


def _find_next_page_url(page: Any, cur_url: str, visited: set[str]) -> str | None:
    """Detect the next pagination link (`rel=next`, `Next`, `»`, `?o=`, `?page=`) in the live DOM."""
    try:
        raw_next = page.evaluate(
            """() => {
                const pick = (el) => el && el.getAttribute('href') ? el.getAttribute('href').trim() : '';
                const rel = document.querySelector('a[rel="next"], link[rel="next"]');
                if (pick(rel)) return pick(rel);
                const aria = document.querySelector('a[aria-label*="next" i], a[title*="next" i], a.next, a.next-page');
                if (pick(aria)) return pick(aria);
                const pagLinks = Array.from(document.querySelectorAll('.pagination a, .paginator a, nav[aria-label*="pag" i] a, menu a, a'));
                for (const a of pagLinks) {
                    const txt = (a.innerText || '').trim().toLowerCase();
                    if (txt === 'next' || txt === 'next page' || txt === 'próxima' || txt === '>' || txt === '»' || txt === '›') {
                        const h = pick(a);
                        if (h && !h.startsWith('#') && !h.startsWith('javascript:')) return h;
                    }
                }
                return '';
            }"""
        )
        if raw_next:
            nxt = urljoin(cur_url, str(raw_next))
            if nxt not in visited and nxt.startswith(("http://", "https://")):
                return nxt
    except Exception:
        pass
    return None


def _pawchive_next_offset_url(cur_url: str, step: int = 50) -> str:
    p = urlparse(cur_url)
    qs = parse_qs(p.query, keep_blank_values=True)
    cur_o = 0
    if qs.get("o") and str(qs["o"][0]).lstrip("-").isdigit():
        cur_o = int(qs["o"][0])
    qs["o"] = [str(cur_o + step)]
    return urlunparse((p.scheme, p.netloc, p.path, "", urlencode(qs, doseq=True), ""))


def _run_pawchive_playwright_item(
    *,
    ws: Workspace,
    ingestor: Ingestor,
    job_id: str,
    item: dict[str, Any],
    options: dict[str, Any],
    sleep_req: list[float],
    user_agent: str,
    pw_cookies: list[dict[str, Any]],
    staging_dir: Path,
    log_file: Path,
    use_archive: bool,
    archive_path: Path,
    archived: set[str],
    max_items: int,
    cancel_event: threading.Event,
    log_cb: Callable[[str, str], None],
    progress_cb: Callable[[int, int], None] | None = None,
) -> RunResult:
    """Pager-aware Playwright Firefox extractor for Pawchive (`pawchive.pw` / `pawchive.st`).

    Walks all listing subpages (`?o=0`, `?o=50`, ..., `?o=400`, ...) via DOM pagination
    and offset progression, fetches full-resolution files/attachments per post with real-time
    progress updates, and ingests with full JSON sidecars.
    """
    from playwright.sync_api import sync_playwright  # type: ignore

    item_id = int(item["id"])
    url = str(item["normalized_url"])
    p = urlparse(url)
    root_origin = f"{p.scheme or 'https'}://{p.netloc}"
    parts = [seg for seg in (p.path or "").split("/") if seg]

    single_post = len(parts) >= 5 and parts[1] == "user" and parts[3] == "post"
    service = parts[0] if len(parts) >= 3 and parts[1] == "user" else "pawchive"
    creator_id = parts[2] if len(parts) >= 3 and parts[1] == "user" else safe_segment(str(item.get("identifier") or ""), "unknown")
    author_fallback = safe_segment(f"{service}_{creator_id}" if creator_id != "unknown" else str(item.get("identifier") or "pawchive"), "pawchive")

    capture_lines: list[str] = [f"engine=playwright-firefox-pawchive url={url} max_items={max_items}"]
    discovered_posts: list[dict[str, Any]] = []
    seen_post_urls: set[str] = set()
    visited_pages: set[str] = set()
    max_pages = 1 if single_post else (120 if max_items == 0 else max(3, min(120, (max_items // 20) + 4)))

    with sync_playwright() as pw:
        browser = pw.firefox.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1366, "height": 900},
            locale="en-US",
            user_agent=user_agent,
        )
        if pw_cookies:
            try:
                context.add_cookies(pw_cookies)
            except Exception as exc:
                capture_lines.append(f"cookie_warning={exc}")
        page = context.new_page()

        if single_post:
            discovered_posts.append({"post_url": url, "service": service, "user": creator_id, "id": parts[4]})
        else:
            cur_url: str | None = url
            for page_idx in range(max_pages):
                if not cur_url or cur_url in visited_pages or cancel_event.is_set():
                    break
                visited_pages.add(cur_url)
                try:
                    resp = page.goto(cur_url, wait_until="domcontentloaded", timeout=35000)
                    status = resp.status if resp else 0
                    page.wait_for_timeout(1600)
                except Exception as exc:
                    capture_lines.append(f"page={page_idx+1} goto_error={exc}")
                    break

                # Wait briefly for client-rendered post cards if needed
                try:
                    page.wait_for_selector("a[href*='/post/'], .post-card, article", timeout=4500)
                except Exception:
                    pass

                post_hrefs: list[str] = page.evaluate(
                    """() => {
                        const out = [];
                        const seen = new Set();
                        for (const a of document.querySelectorAll('a[href*="/post/"]')) {
                            const h = a.getAttribute('href');
                            if (h && !seen.has(h)) {
                                seen.add(h);
                                out.push(h);
                            }
                        }
                        return out;
                    }"""
                ) or []

                new_on_page = 0
                for href in post_hrefs:
                    full_post_url = urljoin(root_origin, href)
                    if full_post_url in seen_post_urls:
                        continue
                    seen_post_urls.add(full_post_url)
                    pparts = [s for s in urlparse(full_post_url).path.split("/") if s]
                    p_srv = pparts[0] if len(pparts) >= 5 else service
                    p_usr = pparts[2] if len(pparts) >= 5 else creator_id
                    p_id = pparts[4] if len(pparts) >= 5 else (pparts[-1] if pparts else "")
                    discovered_posts.append({
                        "post_url": full_post_url,
                        "service": p_srv,
                        "user": p_usr,
                        "id": p_id,
                    })
                    new_on_page += 1

                capture_lines.append(f"page={page_idx+1} status={status} url={cur_url} new_posts={new_on_page}")
                log_cb(
                    "info",
                    f"[playwright-firefox:pawchive] Page {page_idx+1}: found {new_on_page} post(s) ({len(discovered_posts)} total) — {cur_url}",
                )

                if new_on_page == 0:
                    break
                if max_items > 0 and len(discovered_posts) >= max_items:
                    break

                # Prefer DOM "Next" link; fallback to incrementing ?o= by 50 when page looks full
                nxt = _find_next_page_url(page, cur_url, visited_pages)
                if not nxt and new_on_page >= 25:
                    cand = _pawchive_next_offset_url(cur_url, step=50)
                    if cand not in visited_pages:
                        nxt = cand
                cur_url = nxt
                if cur_url:
                    delay_s = random.uniform(max(0.6, sleep_req[0]), max(1.2, sleep_req[1]))
                    if not _sleep_cancelable(delay_s, cancel_event):
                        break

        browser.close()

    log_file.write_text("\n".join(capture_lines) + "\n", encoding="utf-8")

    if cancel_event.is_set():
        return RunResult(ok=False, downloaded=0, duplicates=0, skipped=0)

    if not discovered_posts:
        return RunResult(
            ok=False, downloaded=0, duplicates=0, skipped=0,
            diagnosis=FailureDiagnosis(
                "not_found", False, False, False,
                f"No posts discovered across Pawchive pages starting at {url}.",
            ),
        )

    skipped = 0
    saved_urls: list[str] = []
    headers = {"User-Agent": user_agent, "Referer": url}
    httpx_cookies = {c["name"]: c["value"] for c in pw_cookies} if pw_cookies else None

    with httpx.Client(headers=headers, cookies=httpx_cookies, follow_redirects=True, timeout=35.0) as client:
        for post_meta in discovered_posts:
            if cancel_event.is_set() or (max_items > 0 and len(saved_urls) >= max_items):
                break
            p_srv = post_meta["service"]
            p_usr = post_meta["user"]
            p_id = post_meta["id"]
            if not p_id:
                continue

            api_post_url = f"{root_origin}/api/v1/{p_srv}/user/{p_usr}/post/{p_id}"
            try:
                pr = client.get(api_post_url)
                if pr.status_code >= 400:
                    continue
                pdata = pr.json()
                post_obj = pdata.get("post") if isinstance(pdata, dict) and isinstance(pdata.get("post"), dict) else pdata
                if not isinstance(post_obj, dict):
                    continue
            except Exception:
                continue

            # Gather full-res primary file + attachments
            files_to_dl: list[dict[str, str]] = []
            main_file = post_obj.get("file")
            if isinstance(main_file, dict) and main_file.get("path"):
                files_to_dl.append(main_file)
            for att in (post_obj.get("attachments") or []):
                if isinstance(att, dict) and att.get("path"):
                    files_to_dl.append(att)

            file_root = root_origin.replace("://", "://file.")
            for f_idx, fobj in enumerate(files_to_dl, start=1):
                if cancel_event.is_set() or (max_items > 0 and len(saved_urls) >= max_items):
                    break
                rel_path = str(fobj.get("path") or "")
                murl = rel_path if rel_path.startswith("http") else f"{file_root}/data{rel_path}"
                if use_archive and murl in archived:
                    skipped += 1
                    if progress_cb:
                        progress_cb(0, 1)
                    continue
                try:
                    r = client.get(murl, headers={"Referer": post_meta["post_url"]})
                    if r.status_code >= 400 or len(r.content) < 2_000:
                        continue
                    ct = r.headers.get("content-type") or ""
                    ext = Path(str(fobj.get("name") or rel_path)).suffix.lower() or _ext_from_url_or_ct(murl, ct)
                    h = hashlib.sha1(murl.encode("utf-8")).hexdigest()[:10]
                    fpath = staging_dir / f"pawchive_{safe_segment(p_usr)}_{safe_segment(p_id)}_{f_idx:02d}_{h}{ext}"
                    fpath.write_bytes(r.content)
                    sidecar = {
                        "engine": "playwright-firefox",
                        "platform": "pawchive",
                        "author": f"{p_srv}:{p_usr}",
                        "post_id": str(p_id),
                        "post_url": post_meta["post_url"],
                        "title": post_obj.get("title") or "",
                        "content": post_obj.get("content") or "",
                        "tags": post_obj.get("tags") or [],
                        "date": post_obj.get("published") or post_obj.get("added") or "",
                        "media_url": murl,
                    }
                    Path(str(fpath) + ".json").write_text(json.dumps(sidecar, ensure_ascii=False), encoding="utf-8")
                    saved_urls.append(murl)
                    if progress_cb:
                        progress_cb(1, 0)
                    if len(saved_urls) <= 3 or len(saved_urls) % 10 == 0:
                        log_cb("info", f"[playwright-firefox:pawchive] Downloaded #{len(saved_urls)}: {fpath.name}")
                except Exception:
                    continue

    if use_archive and saved_urls:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with archive_path.open("a", encoding="utf-8") as af:
            for u in saved_urls:
                af.write(u + "\n")

    ing = ingestor.ingest_staging_dir(
        staging_dir,
        platform="pawchive",
        source_url=url,
        job_id=job_id,
        item_id=item_id,
        fallback_author=author_fallback,
        image_options=options.get("image_optimization"),
    )
    opt_note = (
        f" (optimized {ing['optimized']}, saved {ing['saved_bytes'] / (1024 * 1024):.2f} MB)"
        if ing.get("optimized")
        else ""
    )
    log_cb(
        "info",
        f"[playwright-firefox:pawchive] Completed ({len(visited_pages) or 1} page(s)): +{ing['new_assets']} new, "
        f"{ing['duplicate_assets']} duplicates, {skipped} archived{opt_note}.",
    )
    return RunResult(
        ok=True,
        downloaded=ing["new_assets"],
        duplicates=ing["duplicate_assets"],
        skipped=skipped,
    )


def run_playwright_firefox_item(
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
    """Execute a collection item using Playwright Firefox."""
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except ImportError:
        return RunResult(
            ok=False, downloaded=0, duplicates=0, skipped=0,
            diagnosis=FailureDiagnosis(
                "transient", False, False, False,
                "Playwright is not installed in the active environment.",
            ),
        )

    item_id = int(item["id"])
    platform = str(item["platform"])
    url = str(item["normalized_url"])

    staging_dir = ws.job_dir("sandbox", job_id) / f"item_{item_id}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    log_file = ws.job_dir("captures", job_id) / f"item_{item_id}.log"

    use_archive = bool(options.get("use_archive", True))
    archive_path = ws.p("archives", f"playwright_firefox_{platform}.txt")
    archived: set[str] = set()
    if use_archive and archive_path.exists():
        archived = {ln.strip() for ln in archive_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()}

    raw_max = options.get("max_items")
    max_items = 50 if raw_max is None else max(0, int(raw_max))
    max_scrolls = int(options.get("max_scrolls") or max(4, min(25, (max_items or 100) // 4 + 2)))
    override_req = options.get("sleep_request")
    if isinstance(override_req, list) and len(override_req) == 2:
        sleep_req = [max(0.0, float(override_req[0])), max(0.0, float(override_req[1]))]
    else:
        sleep_req = platform_cfg.get("sleep_request") or [1.5, 3.5]

    log_cb("info", f"[playwright-firefox] Starting {platform}:{item.get('kind')} -> {url}")

    pw_cookies: list[dict[str, Any]] = []
    if credential and credential.get("type") == "cookies_file":
        cfile = (credential.get("data") or {}).get("cookie_file")
        if cfile:
            pw_cookies = parse_netscape_cookies_for_playwright(Path(cfile))

    user_agent = str(settings.get("collect.user_agent") or "Mozilla/5.0 (X11; Linux x86_64; rv:136.0) Gecko/20100101 Firefox/136.0")

    if platform == "telegram" and (urlparse(url).hostname or "").lower() == "t.me":
        return _run_telegram_tme_item(
            ws=ws,
            ingestor=ingestor,
            job_id=job_id,
            item=item,
            options=options,
            sleep_req=sleep_req,
            user_agent=user_agent,
            pw_cookies=pw_cookies,
            staging_dir=staging_dir,
            log_file=log_file,
            use_archive=use_archive,
            archive_path=archive_path,
            archived=archived,
            max_items=max_items,
            cancel_event=cancel_event,
            log_cb=log_cb,
            progress_cb=progress_cb,
        )

    if platform == "pawchive":
        return _run_pawchive_playwright_item(
            ws=ws,
            ingestor=ingestor,
            job_id=job_id,
            item=item,
            options=options,
            sleep_req=sleep_req,
            user_agent=user_agent,
            pw_cookies=pw_cookies,
            staging_dir=staging_dir,
            log_file=log_file,
            use_archive=use_archive,
            archive_path=archive_path,
            archived=archived,
            max_items=max_items,
            cancel_event=cancel_event,
            log_cb=log_cb,
            progress_cb=progress_cb,
        )

    net_media: list[str] = []
    seen_net: set[str] = set()
    capture_lines: list[str] = [f"engine=playwright-firefox url={url} cookies={len(pw_cookies)}"]

    status_code = 0
    final_url = url
    title = ""
    body_snippet = ""
    dom_media: list[str] = []

    with sync_playwright() as pw:
        browser = pw.firefox.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1366, "height": 900},
            locale="en-US",
            user_agent=user_agent,
        )
        if pw_cookies:
            try:
                context.add_cookies(pw_cookies)
            except Exception as exc:
                capture_lines.append(f"cookie_warning={exc}")

        page = context.new_page()

        def on_response(resp) -> None:
            try:
                if resp.status != 200:
                    return
                ct = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if ct not in MEDIA_CONTENT_TYPES:
                    return
                cl = int(resp.headers.get("content-length") or 0)
                if cl and cl < 12_000:
                    return
                u = upgrade_media_url(resp.url)
                if _is_candidate_media_url(u) and u not in seen_net:
                    seen_net.add(u)
                    net_media.append(u)
            except Exception:
                pass

        page.on("response", on_response)

        # Pager-aware multi-page + scroll loop
        visited_pages: set[str] = set()
        max_pages = 30 if max_items == 0 else max(1, min(30, (max_items // 12) + 2))
        cur_page_url: str | None = url
        for page_idx in range(max_pages):
            if not cur_page_url or cur_page_url in visited_pages or cancel_event.is_set():
                break
            visited_pages.add(cur_page_url)
            try:
                resp = page.goto(cur_page_url, wait_until="domcontentloaded", timeout=35000)
                status_code = resp.status if resp else 0
                page.wait_for_timeout(2000)
            except Exception as exc:
                if page_idx == 0:
                    browser.close()
                    capture_lines.append(f"goto_error={exc}")
                    log_file.write_text("\n".join(capture_lines) + "\n", encoding="utf-8")
                    return RunResult(
                        ok=False, downloaded=0, duplicates=0, skipped=0,
                        diagnosis=diagnose_output(str(exc), returncode=1),
                    )
                break

            prev_count = len(net_media)
            stagnant = 0
            for step in range(max_scrolls):
                if cancel_event.is_set():
                    break
                try:
                    page.evaluate("window.scrollBy(0, Math.floor(window.innerHeight * 0.95))")
                except Exception:
                    break
                delay_s = random.uniform(max(0.8, sleep_req[0]), max(1.5, sleep_req[1]))
                if not _sleep_cancelable(delay_s, cancel_event):
                    break
                if max_items > 0 and len(net_media) >= max_items * 2:
                    break
                if len(net_media) == prev_count:
                    stagnant += 1
                    if stagnant >= 3:
                        break
                else:
                    stagnant = 0
                    prev_count = len(net_media)

            final_url = page.url
            try:
                if page_idx == 0:
                    title = page.title() or ""
                    body_snippet = (page.inner_text("body") or "")[:1500]
                page_dom = page.evaluate(
                    """() => {
                        const out = [];
                        for (const img of document.querySelectorAll('img')) {
                            const w = img.naturalWidth || img.width || 0;
                            const h = img.naturalHeight || img.height || 0;
                            if (w >= 200 && h >= 200 && img.currentSrc) out.push(img.currentSrc);
                        }
                        for (const v of document.querySelectorAll('video')) {
                            if (v.currentSrc) out.push(v.currentSrc);
                            for (const s of v.querySelectorAll('source')) {
                                if (s.src) out.push(s.src);
                            }
                        }
                        return out;
                    }"""
                ) or []
                dom_media.extend(page_dom)
            except Exception:
                pass

            if max_items > 0 and (len(net_media) + len(dom_media)) >= max_items * 2:
                break
            nxt = _find_next_page_url(page, final_url, visited_pages)
            if not nxt:
                break
            log_cb("info", f"[playwright-firefox] Page {page_idx+1} complete; advancing to next page -> {nxt}")
            cur_page_url = nxt

        browser.close()

    if cancel_event.is_set():
        return RunResult(ok=False, downloaded=0, duplicates=0, skipped=0)

    merged: list[str] = []
    seen_all: set[str] = set()
    for raw_u in [*dom_media, *net_media]:
        u = upgrade_media_url(raw_u)
        if _is_candidate_media_url(u) and u not in seen_all:
            seen_all.add(u)
            merged.append(u)

    capture_lines.append(f"status={status_code} final_url={final_url} title={title[:100]} candidates={len(merged)}")
    log_file.write_text("\n".join(capture_lines) + "\n", encoding="utf-8")

    # Block / CAPTCHA / login-wall check (never bypass!)
    diag_blob = f"HTTP {status_code}\n{final_url}\n{title}\n{body_snippet[:600]}"
    diag = diagnose_output(diag_blob, returncode=0 if status_code < 400 else status_code)
    if diag.kind in ("captcha", "rate_limit"):
        return RunResult(ok=False, downloaded=0, duplicates=0, skipped=0, diagnosis=diag)
    if (LOGIN_WALL_URL_PATTERNS.search(final_url) or diag.kind == "auth") and len(merged) == 0:
        return RunResult(
            ok=False, downloaded=0, duplicates=0, skipped=0,
            diagnosis=FailureDiagnosis(
                "auth", False, True, True,
                f"Login required on {platform} ({final_url}). Add cookies or use a public URL.",
            ),
        )
    if status_code >= 400 and len(merged) == 0:
        return RunResult(ok=False, downloaded=0, duplicates=0, skipped=0, diagnosis=diag)

    # Download candidate media files
    skipped = 0
    saved_urls: list[str] = []
    author = safe_segment(str(item.get("identifier") or "").lstrip("@"), "unknown")
    headers = {"User-Agent": user_agent, "Referer": final_url}
    httpx_cookies = {c["name"]: c["value"] for c in pw_cookies} if pw_cookies else None

    with httpx.Client(headers=headers, cookies=httpx_cookies, follow_redirects=True, timeout=30.0) as client:
        for idx, murl in enumerate(merged):
            if cancel_event.is_set() or (max_items > 0 and len(saved_urls) >= max_items):
                break
            if use_archive and murl in archived:
                skipped += 1
                if progress_cb:
                    progress_cb(0, 1)
                continue
            try:
                r = client.get(murl)
                if r.status_code >= 400 or len(r.content) < 8_000:
                    continue
                ct = r.headers.get("content-type") or ""
                if ct and not ct.lower().startswith(("image/", "video/")):
                    continue
                ext = _ext_from_url_or_ct(murl, ct)
                h = hashlib.sha1(murl.encode("utf-8")).hexdigest()[:12]
                fpath = staging_dir / f"{platform}_{author}_{idx+1:04d}_{h}{ext}"
                fpath.write_bytes(r.content)
                meta = {
                    "engine": "playwright-firefox",
                    "platform": platform,
                    "author": author,
                    "post_url": final_url,
                    "media_url": murl,
                    "title": title,
                }
                Path(str(fpath) + ".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                saved_urls.append(murl)
                if progress_cb:
                    progress_cb(1, 0)
                if len(saved_urls) <= 3 or len(saved_urls) % 10 == 0:
                    log_cb("info", f"[playwright-firefox] Downloaded #{len(saved_urls)}: {fpath.name}")
            except Exception:
                continue

    if use_archive and saved_urls:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with archive_path.open("a", encoding="utf-8") as af:
            for u in saved_urls:
                af.write(u + "\n")

    ing = ingestor.ingest_staging_dir(
        staging_dir,
        platform=platform,
        source_url=final_url,
        job_id=job_id,
        item_id=item_id,
        fallback_author=author,
        image_options=options.get("image_optimization"),
    )
    opt_note = (
        f" (optimized {ing['optimized']}, saved {ing['saved_bytes'] / (1024 * 1024):.2f} MB)"
        if ing.get("optimized")
        else ""
    )
    log_cb(
        "info",
        f"[playwright-firefox] Completed: +{ing['new_assets']} new, "
        f"{ing['duplicate_assets']} duplicates, {skipped} archived{opt_note}.",
    )
    return RunResult(
        ok=True,
        downloaded=ing["new_assets"],
        duplicates=ing["duplicate_assets"],
        skipped=skipped,
    )
