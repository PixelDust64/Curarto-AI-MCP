"""Extração, normalização e segmentação/classificação de URLs.

Identifica automaticamente:
- Plataforma: x, instagram, reddit, bluesky, pixiv, furaffinity, deviantart,
  newgrounds, tumblr, kemono, artstation, boorus (e621, danbooru, gelbooru, etc.)
  ou qualquer um dos 300+ extratores do gallery-dl.
- Tipo de alvo (`kind`):
  `profile` | `post` | `thread` | `subreddit` | `search` | `tag_search` |
  `stories` | `highlights` | `collection` | `media` | `unknown`
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from .platforms import BOORU_SOURCES

URL_RE = re.compile(
    r"""(?xi)
    \b(
      (?:https?://|booru://)
      [^\s<>"'`)\]]+
    )
    """
)

X_MIRRORS = {
    "twitter.com", "www.twitter.com", "mobile.twitter.com",
    "x.com", "www.x.com", "mobile.x.com",
    "fxtwitter.com", "vxtwitter.com", "fixupx.com", "fixvx.com", "twittpr.com",
}
X_RESERVED = {
    "home", "explore", "search", "notifications", "messages", "settings",
    "i", "intent", "compose", "login", "signup", "tos", "privacy", "hashtag",
}

IG_MIRRORS = {"instagram.com", "www.instagram.com", "ddinstagram.com", "kkinstagram.com"}
IG_RESERVED = {"explore", "accounts", "direct", "reels", "stories", "p", "reel", "tv", "about", "legal"}

REDDIT_MIRRORS = {"reddit.com", "www.reddit.com", "old.reddit.com", "new.reddit.com", "np.reddit.com"}
TG_MIRRORS = {"t.me", "www.t.me", "telegram.me", "www.telegram.me", "telegram.dog"}
TG_RESERVED = {"s", "joinchat", "addstickers", "addemoji", "iv", "proxy", "share", "socks", "login", "contact"}


@dataclass
class ClassifiedLink:
    raw: str
    normalized_url: str
    platform: str
    kind: str
    identifier: str
    engine: str          # gallery-dl | booru
    auth_hint: str       # optional | recommended | required
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_raw_urls(text: str, filename: str = "") -> list[str]:
    """Extrai URLs únicas preservando ordem de `.txt`, `.csv`, `.json`, `.html` ou texto livre."""
    ext = (filename.rsplit(".", 1)[-1].lower() if "." in filename else "")
    candidates: list[str] = []

    if ext == "json":
        try:
            data = json.loads(text)
            _collect_strings(data, candidates)
        except Exception:
            candidates.append(text)
    elif ext == "csv":
        reader = csv.reader(io.StringIO(text))
        for row in reader:
            candidates.extend(row)
    else:
        candidates.append(text)

    found: list[str] = []
    seen: set[str] = set()
    for chunk in candidates:
        for m in URL_RE.finditer(chunk):
            u = m.group(1).rstrip(".,;:!?)]}>\"'")
            if u not in seen:
                seen.add(u)
                found.append(u)
    return found


def _collect_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for x in obj:
            _collect_strings(x, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, out)


def normalize_url(raw: str) -> str:
    raw = raw.strip()
    if raw.lower().startswith("booru://"):
        return raw
    p = urlparse(raw)
    host = (p.hostname or "").lower()
    if host.startswith("nitter.") or host in X_MIRRORS:
        host = "x.com"
    elif host in IG_MIRRORS:
        host = "www.instagram.com"
    elif host in REDDIT_MIRRORS:
        host = "www.reddit.com"
    elif host in ("pexels.com", "www.pexels.com"):
        host = "www.pexels.com"
    elif host in TG_MIRRORS:
        host = "t.me"

    # Normaliza caminhos localizados do Pexels (ex.: /pt-br/procurar/gato/ -> /search/gato/)
    raw_path = p.path or "/"
    if host == "www.pexels.com":
        raw_path = re.sub(r"^/[a-z]{2}(?:-[a-z]{2})?/", "/", raw_path, flags=re.I)
        raw_path = re.sub(r"^/(?:procurar|buscar|suche|chercher)/", "/search/", raw_path, flags=re.I)
        raw_path = re.sub(r"^/(?:foto|fotos)/", "/photo/", raw_path, flags=re.I)
        raw_path = re.sub(r"^/(?:colecoes|colecciones)/", "/collections/", raw_path, flags=re.I)
    elif host == "t.me":
        tg_parts = [seg for seg in raw_path.split("/") if seg]
        # Upgrade bare channel link https://t.me/<channel> -> https://t.me/s/<channel> (public web preview)
        if (
            len(tg_parts) == 1
            and not tg_parts[0].startswith("+")
            and tg_parts[0].lower() not in TG_RESERVED
        ):
            raw_path = f"/s/{tg_parts[0]}"

    # Remove parâmetros de rastreamento comuns mantendo queries úteis (tags, q, page, id, etc.)
    qs = parse_qs(p.query, keep_blank_values=False)
    for tracking in ("utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "s", "t", "igsh", "igshid"):
        if host in ("x.com", "www.instagram.com", "www.reddit.com", "www.pexels.com"):
            qs.pop(tracking, None)
    clean_query = urlencode(qs, doseq=True)
    netloc = f"{host}:{p.port}" if p.port else host
    path = re.sub(r"/{2,}", "/", raw_path)
    frag = p.fragment if host.endswith("telegram.org") else ""
    return urlunparse(("https" if p.scheme in ("http", "https") else p.scheme, netloc, path, "", clean_query, frag))


def classify_url(raw: str) -> ClassifiedLink:
    norm = normalize_url(raw)

    # Sintaxe rápida booru://<fonte>/<tags>
    if norm.lower().startswith("booru://"):
        rest = norm[len("booru://"):]
        src, _, tags = rest.partition("/")
        src = src.lower()
        tags_clean = tags.replace("+", " ").strip()
        if src in BOORU_SOURCES:
            return ClassifiedLink(
                raw=raw, normalized_url=norm, platform=src, kind="tag_search",
                identifier=tags_clean or "*", engine="booru",
                auth_hint="optional", notes=f"Search via native {BOORU_SOURCES[src]['label']} adapter",
            )

    p = urlparse(norm)
    host = (p.hostname or "").lower()
    parts = [seg for seg in (p.path or "").split("/") if seg]
    qs = parse_qs(p.query)

    # ---- Hugging Face Datasets --------------------------------------------
    if host in ("huggingface.co", "www.huggingface.co", "hf.co") and len(parts) >= 3 and parts[0] == "datasets":
        repo_id = f"{parts[1]}/{parts[2]}"
        note = f"Hugging Face dataset ({repo_id})"
        if len(parts) >= 5 and parts[3] in ("tree", "blob", "resolve"):
            note = f"Hugging Face dataset ({repo_id} @ {parts[4]})"
        elif len(parts) >= 4 and parts[3] == "viewer":
            note = f"Hugging Face dataset viewer ({repo_id})"
        return ClassifiedLink(
            raw=raw,
            normalized_url=norm,
            platform="huggingface",
            kind="collection",
            identifier=repo_id,
            engine="huggingface",
            auth_hint="optional",
            notes=note,
        )

    # ---- X / Twitter -------------------------------------------------------
    if host == "x.com":
        if len(parts) >= 3 and parts[1] == "status":
            return ClassifiedLink(raw, norm, "x", "post", f"@{parts[0]}/{parts[2]}", "gallery-dl", "optional",
                                  "Individual tweet/post")
        if len(parts) >= 3 and parts[0] == "i" and parts[1] in ("bookmarks", "lists"):
            return ClassifiedLink(raw, norm, "x", "collection", "/".join(parts[1:3]), "gallery-dl", "required",
                                  f"X collection ({parts[1]})")
        if parts and parts[0] == "search":
            q = (qs.get("q") or [""])[0]
            return ClassifiedLink(raw, norm, "x", "search", q or "search", "gallery-dl", "required", "X search")
        if parts and parts[0] == "hashtag" and len(parts) >= 2:
            return ClassifiedLink(raw, norm, "x", "tag_search", f"#{parts[1]}", "gallery-dl", "required", "X hashtag")
        if parts and parts[0].lower() not in X_RESERVED:
            sub = parts[1].lower() if len(parts) > 1 else "timeline"
            # For artist curation on X, /media is usually cleaner when only @handle is given
            note = f"Profile @{parts[0]} ({sub})"
            return ClassifiedLink(raw, norm, "x", "profile", f"@{parts[0]}", "gallery-dl", "required", note)
        return ClassifiedLink(raw, norm, "x", "unknown", host, "gallery-dl", "required")

    # ---- Instagram ---------------------------------------------------------
    if host.endswith("instagram.com"):
        if len(parts) >= 2 and parts[0] in ("p", "reel", "tv"):
            return ClassifiedLink(raw, norm, "instagram", "post", parts[1], "gallery-dl", "recommended",
                                  f"Instagram post ({parts[0]})")
        if len(parts) >= 2 and parts[0] == "stories":
            if parts[1] == "highlights" and len(parts) >= 3:
                return ClassifiedLink(raw, norm, "instagram", "highlights", parts[2], "gallery-dl", "required",
                                      "Story highlights")
            return ClassifiedLink(raw, norm, "instagram", "stories", f"@{parts[1]}", "gallery-dl", "required",
                                  "User stories")
        if len(parts) >= 3 and parts[0] == "explore" and parts[1] == "tags":
            return ClassifiedLink(raw, norm, "instagram", "tag_search", f"#{parts[2]}", "gallery-dl", "required",
                                  "Instagram tag")
        if parts and parts[0].lower() not in IG_RESERVED:
            return ClassifiedLink(raw, norm, "instagram", "profile", f"@{parts[0]}", "gallery-dl", "required",
                                  f"Instagram profile @{parts[0]}")
        return ClassifiedLink(raw, norm, "instagram", "unknown", host, "gallery-dl", "required")

    # ---- Reddit ------------------------------------------------------------
    if host.endswith("reddit.com") or host == "redd.it":
        if host == "redd.it" and parts:
            return ClassifiedLink(raw, norm, "reddit", "thread", parts[0], "gallery-dl", "optional", "Reddit short thread")
        if len(parts) >= 4 and parts[0] == "r" and parts[2] == "comments":
            return ClassifiedLink(raw, norm, "reddit", "thread", f"r/{parts[1]}/{parts[3]}", "gallery-dl", "optional",
                                  f"Thread in r/{parts[1]}")
        if len(parts) >= 2 and parts[0] == "r":
            if len(parts) >= 3 and parts[2] == "search":
                return ClassifiedLink(raw, norm, "reddit", "search", f"r/{parts[1]}", "gallery-dl", "optional")
            return ClassifiedLink(raw, norm, "reddit", "subreddit", f"r/{parts[1]}", "gallery-dl", "optional",
                                  f"Subreddit r/{parts[1]}")
        if len(parts) >= 2 and parts[0] in ("user", "u"):
            if len(parts) >= 4 and parts[2] == "comments":
                return ClassifiedLink(raw, norm, "reddit", "thread", f"u/{parts[1]}/{parts[3]}", "gallery-dl", "optional")
            return ClassifiedLink(raw, norm, "reddit", "profile", f"u/{parts[1]}", "gallery-dl", "optional",
                                  f"Reddit profile u/{parts[1]}")
        if parts and parts[0] == "gallery" and len(parts) >= 2:
            return ClassifiedLink(raw, norm, "reddit", "post", parts[1], "gallery-dl", "optional", "Reddit gallery")

    # ---- Bluesky -----------------------------------------------------------
    if host == "bsky.app":
        if len(parts) >= 4 and parts[0] == "profile" and parts[2] == "post":
            return ClassifiedLink(raw, norm, "bluesky", "post", f"{parts[1]}/{parts[3]}", "gallery-dl", "optional")
        if len(parts) >= 2 and parts[0] == "profile":
            return ClassifiedLink(raw, norm, "bluesky", "profile", parts[1], "gallery-dl", "optional")
        if parts and parts[0] == "search":
            return ClassifiedLink(raw, norm, "bluesky", "search", (qs.get("q") or [""])[0], "gallery-dl", "optional")

    # ---- Pixiv -------------------------------------------------------------
    if host.endswith("pixiv.net"):
        lang_trimmed = parts[1:] if (parts and len(parts[0]) == 2) else parts
        if len(lang_trimmed) >= 2 and lang_trimmed[0] == "artworks":
            return ClassifiedLink(raw, norm, "pixiv", "post", lang_trimmed[1], "gallery-dl", "recommended")
        if len(lang_trimmed) >= 2 and lang_trimmed[0] == "users":
            return ClassifiedLink(raw, norm, "pixiv", "profile", f"user:{lang_trimmed[1]}", "gallery-dl", "required")
        if len(lang_trimmed) >= 2 and lang_trimmed[0] == "tags":
            return ClassifiedLink(raw, norm, "pixiv", "tag_search", lang_trimmed[1], "gallery-dl", "required")

    # ---- FurAffinity -------------------------------------------------------
    if host.endswith("furaffinity.net"):
        if len(parts) >= 2 and parts[0] == "view":
            return ClassifiedLink(raw, norm, "furaffinity", "post", parts[1], "gallery-dl", "recommended")
        if len(parts) >= 2 and parts[0] in ("user", "gallery", "scraps", "favorites"):
            return ClassifiedLink(raw, norm, "furaffinity", "profile", parts[1], "gallery-dl", "recommended")
        if parts and parts[0] == "search":
            return ClassifiedLink(raw, norm, "furaffinity", "search", (qs.get("q") or [""])[0], "gallery-dl", "recommended")

    # ---- DeviantArt --------------------------------------------------------
    if host.endswith("deviantart.com"):
        if len(parts) >= 3 and parts[1] == "art":
            return ClassifiedLink(raw, norm, "deviantart", "post", f"{parts[0]}/{parts[2]}", "gallery-dl", "optional")
        if parts and parts[0] == "tag" and len(parts) >= 2:
            return ClassifiedLink(raw, norm, "deviantart", "tag_search", parts[1], "gallery-dl", "optional")
        if parts:
            return ClassifiedLink(raw, norm, "deviantart", "profile", parts[0], "gallery-dl", "optional")

    # ---- Newgrounds / ArtStation / Kemono / Tumblr -------------------------
    if host.endswith("newgrounds.com"):
        if host == "www.newgrounds.com" and len(parts) >= 3 and parts[0] == "art" and parts[1] == "view":
            return ClassifiedLink(raw, norm, "newgrounds", "post", "/".join(parts[2:]), "gallery-dl", "optional")
        sub = host.split(".")[0]
        if sub not in ("www", "newgrounds"):
            return ClassifiedLink(raw, norm, "newgrounds", "profile", sub, "gallery-dl", "optional")

    if host.endswith("artstation.com"):
        if len(parts) >= 2 and parts[0] == "artwork":
            return ClassifiedLink(raw, norm, "artstation", "post", parts[1], "gallery-dl", "optional")
        if parts:
            return ClassifiedLink(raw, norm, "artstation", "profile", parts[0], "gallery-dl", "optional")

    # ---- Pexels ------------------------------------------------------------
    if host.endswith("pexels.com"):
        if len(parts) >= 2 and parts[0] == "search":
            return ClassifiedLink(raw, norm, "pexels", "search", parts[1], "gallery-dl", "optional",
                                  f"Pexels search ({parts[1]})")
        if len(parts) >= 2 and parts[0] == "collections":
            return ClassifiedLink(raw, norm, "pexels", "collection", parts[1], "gallery-dl", "optional",
                                  f"Pexels collection ({parts[1]})")
        if len(parts) >= 2 and parts[0] == "photo":
            return ClassifiedLink(raw, norm, "pexels", "post", parts[1], "gallery-dl", "optional",
                                  "Pexels single photo")
        if parts and parts[0].startswith("@"):
            return ClassifiedLink(raw, norm, "pexels", "profile", parts[0], "gallery-dl", "optional",
                                  f"Pexels photographer {parts[0]}")

    # ---- Cara (cara.app) ---------------------------------------------------
    if host in ("cara.app", "www.cara.app"):
        if len(parts) >= 2 and parts[0] == "post":
            return ClassifiedLink(raw, norm, "cara", "post", parts[1], "gallery-dl", "optional",
                                  "Cara artwork post")
        if parts and parts[0] not in ("explore", "search", "login", "signup", "about", "jobs"):
            return ClassifiedLink(raw, norm, "cara", "profile", f"@{parts[0]}", "gallery-dl", "optional",
                                  f"Cara portfolio @{parts[0]}")
        return ClassifiedLink(raw, norm, "cara", "search", parts[0] if parts else "cara", "gallery-dl", "optional")

    # ---- Inkbunny ----------------------------------------------------------
    if host.endswith("inkbunny.net"):
        if len(parts) >= 2 and parts[0] == "s":
            return ClassifiedLink(raw, norm, "inkbunny", "post", parts[1], "gallery-dl", "recommended",
                                  "Inkbunny submission")
        if parts and parts[0].endswith(".php"):
            return ClassifiedLink(raw, norm, "inkbunny", "search", parts[0], "gallery-dl", "recommended")
        if parts:
            return ClassifiedLink(raw, norm, "inkbunny", "profile", parts[-1], "gallery-dl", "recommended",
                                  f"Inkbunny gallery ({parts[-1]})")

    # ---- Telegram (t.me / web.telegram.org) --------------------------------
    if host == "t.me":
        if parts and (parts[0].startswith("+") or parts[0].lower() == "joinchat"):
            inv = parts[-1]
            return ClassifiedLink(
                raw, norm, "telegram", "collection", inv, "playwright-firefox", "required",
                "Private Telegram invite link (requires authenticated Telegram session)",
            )
        if len(parts) >= 3 and parts[0] == "s" and parts[2].isdigit():
            return ClassifiedLink(
                raw, norm, "telegram", "post", f"@{parts[1]}/{parts[2]}", "playwright-firefox", "optional",
                f"Telegram channel post @{parts[1]}/{parts[2]}",
            )
        if len(parts) >= 2 and parts[0] == "s":
            return ClassifiedLink(
                raw, norm, "telegram", "profile", f"@{parts[1]}", "playwright-firefox", "optional",
                f"Telegram public channel @{parts[1]} (web preview)",
            )
        if len(parts) >= 2 and parts[0].lower() not in TG_RESERVED and parts[1].isdigit():
            return ClassifiedLink(
                raw, norm, "telegram", "post", f"@{parts[0]}/{parts[1]}", "playwright-firefox", "optional",
                f"Telegram channel post @{parts[0]}/{parts[1]}",
            )
        return ClassifiedLink(
            raw, norm, "telegram", "unknown", parts[0] if parts else "t.me", "playwright-firefox", "optional",
            "Telegram web link",
        )

    if host.endswith("web.telegram.org"):
        frag = (p.fragment or "").lstrip("#?/")
        ident = frag or "web-client"
        return ClassifiedLink(
            raw, norm, "telegram", "collection", ident, "playwright-firefox", "required",
            "Telegram Web SPA (requires authenticated MTProto browser profile)",
        )

    if any(host.endswith(d) for d in ("kemono.su", "kemono.party", "coomer.su", "coomer.party")):
        if "post" in parts:
            return ClassifiedLink(raw, norm, "kemono", "post", parts[-1], "gallery-dl", "optional")
        if "user" in parts:
            return ClassifiedLink(raw, norm, "kemono", "profile", "/".join(parts[:3]), "gallery-dl", "optional")

    # ---- Pawchive (pawchive.pw / pawchive.st) ------------------------------
    if any(host.endswith(d) for d in ("pawchive.pw", "pawchive.st")):
        if len(parts) >= 5 and parts[1] == "user" and parts[3] == "post":
            return ClassifiedLink(
                raw, norm, "pawchive", "post", f"{parts[0]}/{parts[2]}/{parts[4]}", "gallery-dl", "optional",
                f"Pawchive post ({parts[0]})",
            )
        if len(parts) >= 3 and parts[1] == "user":
            return ClassifiedLink(
                raw, norm, "pawchive", "profile", f"{parts[0]}/{parts[2]}", "gallery-dl", "optional",
                f"Pawchive creator ({parts[0]})",
            )
        if parts and parts[0] == "favorites":
            return ClassifiedLink(
                raw, norm, "pawchive", "collection", "favorites", "gallery-dl", "required",
                "Pawchive account favorites (requires cookies)",
            )
        if parts and parts[0] in ("posts", "artists", "search_hash"):
            q_val = (qs.get("q") or qs.get("tag") or [parts[-1]])[0]
            return ClassifiedLink(
                raw, norm, "pawchive", "search", str(q_val), "gallery-dl", "optional",
                f"Pawchive {parts[0]}",
            )
        return ClassifiedLink(raw, norm, "pawchive", "unknown", host, "gallery-dl", "optional")

    if host.endswith("tumblr.com"):
        sub = host.split(".")[0]
        if len(parts) >= 2 and parts[0] == "post":
            return ClassifiedLink(raw, norm, "tumblr", "post", f"{sub}/{parts[1]}", "gallery-dl", "optional")
        if parts and parts[0] not in ("search", "tagged"):
            return ClassifiedLink(raw, norm, "tumblr", "profile", parts[0] if sub == "www" else sub, "gallery-dl", "optional")
        return ClassifiedLink(raw, norm, "tumblr", "tag_search", parts[-1] if parts else sub, "gallery-dl", "optional")

    # ---- Boorus nativos (e621, e926, danbooru, gelbooru, safebooru, rule34, konachan, yandere) ----
    for bkey, bcfg in BOORU_SOURCES.items():
        if any(host == h or host.endswith("." + h) for h in bcfg["site_hosts"]):
            tags_q = (qs.get("tags") or [""])[0].strip()
            # Post único: /posts/12345 ou /post/show/12345 ou s=post&q=index&id=123 ou s=view&id=123
            if (len(parts) >= 2 and parts[0] in ("posts", "post") and parts[-1].isdigit()):
                return ClassifiedLink(raw, norm, bkey, "post", parts[-1], "gallery-dl", "optional",
                                      f"Individual post on {bcfg['label']}")
            if (qs.get("s") == ["view"] and qs.get("id")):
                return ClassifiedLink(raw, norm, bkey, "post", qs["id"][0], "gallery-dl", "optional",
                                      f"Individual post on {bcfg['label']}")
            return ClassifiedLink(
                raw, norm, bkey, "tag_search", tags_q or "*", "booru", "optional",
                f"Collect via {bcfg['label']} (tags: {tags_q or 'all'})",
            )

    # ---- Direct media link -------------------------------------------------
    if any(p.path.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".webm")):
        return ClassifiedLink(raw, norm, "other", "media", parts[-1] if parts else host, "gallery-dl", "optional",
                              "Direct media file")

    # ---- Fallback: consultar todas as 277+ categorias do gallery_dl --------
    try:
        from gallery_dl import extractor as gdl_ext  # type: ignore

        ex = gdl_ext.find(norm)
        if ex is not None:
            raw_cat = getattr(ex, "category", "other") or "other"
            cat = "x" if raw_cat == "twitter" else raw_cat
            subcat = getattr(ex, "subcategory", "unknown") or "unknown"
            kind_map = {
                "user": "profile", "profile": "profile", "gallery": "profile", "timeline": "profile",
                "post": "post", "status": "post", "issue": "post", "illust": "post", "image": "post", "pin": "post",
                "tag": "tag_search", "search": "search", "subreddit": "subreddit",
                "collection": "collection", "board": "collection", "album": "collection",
            }
            return ClassifiedLink(
                raw, norm, cat,
                kind_map.get(subcat, subcat), f"{cat}:{subcat}", "gallery-dl", "optional",
                f"Supported by gallery-dl ({raw_cat}/{subcat})",
            )
    except Exception:
        pass

    return ClassifiedLink(raw, norm, "other", "unknown", host or norm[:40], "gallery-dl", "optional",
                          "Generic domain — will attempt via gallery-dl")


def classify_many(raw_urls: list[str]) -> dict[str, Any]:
    items = [classify_url(u).to_dict() for u in raw_urls]
    by_platform: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    for it in items:
        by_platform[it["platform"]] = by_platform.get(it["platform"], 0) + 1
        by_kind[it["kind"]] = by_kind.get(it["kind"], 0) + 1
    return {
        "total": len(items),
        "by_platform": by_platform,
        "by_kind": by_kind,
        "items": items,
    }
