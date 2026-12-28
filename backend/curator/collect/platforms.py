"""Catálogo de plataformas, políticas anti-bloqueio (intervalos aleatórios, backoff,
cooldown) e fontes nativas de Booru/JSON portadas do Dataset-Curation-Tool.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

# Políticas padrão por plataforma (intervalos [min, max] em segundos).
DEFAULT_PLATFORMS: dict[str, dict[str, Any]] = {
    "x": {
        "label": "X (Twitter)",
        "engine": "gallery-dl",
        "extractor_key": "twitter",
        "auth_recommended": True,
        "required_cookies": ["auth_token", "ct0"],
        "cookie_domains": [".x.com", ".twitter.com"],
        "sleep_request": [2.0, 5.5],
        "sleep_download": [1.0, 3.0],
        "sleep_item": [4.0, 10.0],
        "cooldown_429_s": [180, 420],
        "notes": "Perfis e abas /media exigem cookies autenticados (auth_token + ct0).",
    },
    "instagram": {
        "label": "Instagram",
        "engine": "gallery-dl",
        "extractor_key": "instagram",
        "auth_recommended": True,
        "required_cookies": ["sessionid"],
        "cookie_domains": [".instagram.com"],
        "sleep_request": [4.0, 9.5],
        "sleep_download": [1.5, 4.0],
        "sleep_item": [8.0, 18.0],
        "cooldown_429_s": [300, 900],
        "notes": "Instagram aplica rate-limit agressivo e checkpoints; mantenha intervalos altos.",
    },
    "reddit": {
        "label": "Reddit",
        "engine": "gallery-dl",
        "extractor_key": "reddit",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".reddit.com"],
        "sleep_request": [1.5, 3.5],
        "sleep_download": [0.5, 2.0],
        "sleep_item": [2.0, 5.0],
        "cooldown_429_s": [120, 300],
        "notes": "Suporta perfis (/user/), subreddits (/r/) e threads (/comments/).",
    },
    "bluesky": {
        "label": "Bluesky",
        "engine": "gallery-dl",
        "extractor_key": "bluesky",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".bsky.app"],
        "sleep_request": [1.0, 2.5],
        "sleep_download": [0.5, 1.5],
        "sleep_item": [2.0, 4.0],
        "cooldown_429_s": [60, 180],
        "notes": "API ATProto aberta para perfis públicos.",
    },
    "pixiv": {
        "label": "Pixiv",
        "engine": "gallery-dl",
        "extractor_key": "pixiv",
        "auth_recommended": True,
        "required_cookies": ["PHPSESSID"],
        "cookie_domains": [".pixiv.net"],
        "sleep_request": [2.0, 4.5],
        "sleep_download": [1.0, 2.5],
        "sleep_item": [3.0, 7.0],
        "cooldown_429_s": [180, 420],
        "notes": "Obras +18 e perfis completos exigem login/refresh token ou PHPSESSID.",
    },
    "furaffinity": {
        "label": "FurAffinity",
        "engine": "gallery-dl",
        "extractor_key": "furaffinity",
        "auth_recommended": True,
        "required_cookies": ["a", "b"],
        "cookie_domains": [".furaffinity.net"],
        "sleep_request": [1.5, 3.5],
        "sleep_download": [0.8, 2.0],
        "sleep_item": [2.5, 5.5],
        "cooldown_429_s": [120, 300],
        "notes": "Cookies 'a' e 'b' necessários para conteúdo adulto/restrito.",
    },
    "deviantart": {
        "label": "DeviantArt",
        "engine": "gallery-dl",
        "extractor_key": "deviantart",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".deviantart.com"],
        "sleep_request": [1.5, 3.5],
        "sleep_download": [0.8, 2.0],
        "sleep_item": [2.5, 6.0],
        "cooldown_429_s": [120, 300],
        "notes": "Suporta galerias de artistas, favoritos e deviations individuais.",
    },
    "newgrounds": {
        "label": "Newgrounds",
        "engine": "gallery-dl",
        "extractor_key": "newgrounds",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".newgrounds.com"],
        "sleep_request": [1.5, 3.5],
        "sleep_download": [0.8, 2.0],
        "sleep_item": [2.0, 5.0],
        "cooldown_429_s": [120, 240],
        "notes": "Portfólios de arte e submissões individuais.",
    },
    "tumblr": {
        "label": "Tumblr",
        "engine": "gallery-dl",
        "extractor_key": "tumblr",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".tumblr.com"],
        "sleep_request": [1.2, 3.0],
        "sleep_download": [0.5, 1.8],
        "sleep_item": [2.0, 4.5],
        "cooldown_429_s": [120, 240],
        "notes": "Blogs, tags e posts individuais.",
    },
    "kemono": {
        "label": "Kemono / Coomer",
        "engine": "gallery-dl",
        "extractor_key": "kemono",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [],
        "sleep_request": [1.5, 3.5],
        "sleep_download": [0.8, 2.5],
        "sleep_item": [2.5, 5.0],
        "cooldown_429_s": [120, 300],
        "notes": "Arquivos públicos por criador ou post.",
    },
    "pawchive": {
        "label": "Pawchive",
        "engine": "gallery-dl",
        "extractor_key": "pawchive",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".pawchive.pw", ".pawchive.st"],
        "sleep_request": [1.0, 2.0],
        "sleep_download": [0.5, 1.5],
        "sleep_item": [1.5, 3.5],
        "cooldown_429_s": [120, 300],
        "notes": "Pawchive API v1 (creator profiles /{service}/user/{id}, posts, /posts search, /artists, and /favorites with cookies).",
    },
    "artstation": {
        "label": "ArtStation",
        "engine": "gallery-dl",
        "extractor_key": "artstation",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".artstation.com"],
        "sleep_request": [1.5, 3.5],
        "sleep_download": [0.8, 2.0],
        "sleep_item": [2.0, 5.0],
        "cooldown_429_s": [120, 300],
        "notes": "Portfolios and artwork projects (/artwork/).",
    },
    "pexels": {
        "label": "Pexels",
        "engine": "gallery-dl",
        "extractor_key": "pexels",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".pexels.com"],
        "sleep_request": [1.0, 2.0],
        "sleep_download": [0.5, 1.5],
        "sleep_item": [1.5, 3.0],
        "cooldown_429_s": [180, 600],
        "notes": "Supports searches (/search/), collections (/collections/), @photographers, and /photo/ pages.",
    },
    "cara": {
        "label": "Cara",
        "engine": "gallery-dl",
        "extractor_key": "cara",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".cara.app"],
        "sleep_request": [1.0, 2.5],
        "sleep_download": [0.5, 1.5],
        "sleep_item": [2.0, 4.0],
        "cooldown_429_s": [120, 300],
        "notes": "Artist portfolios and posts on cara.app.",
    },
    "inkbunny": {
        "label": "Inkbunny",
        "engine": "gallery-dl",
        "extractor_key": "inkbunny",
        "auth_recommended": True,
        "required_cookies": [],
        "cookie_domains": [".inkbunny.net"],
        "sleep_request": [1.2, 2.8],
        "sleep_download": [0.5, 1.5],
        "sleep_item": [2.0, 4.0],
        "cooldown_429_s": [120, 300],
        "notes": "User galleries, submissions (/s/), favorites, and searches.",
    },
    "telegram": {
        "label": "Telegram (Web / Public Channels)",
        "engine": "playwright-firefox",
        "extractor_key": "telegram",
        "auth_recommended": False,
        "required_cookies": [],
        "cookie_domains": [".telegram.org", ".web.telegram.org", ".t.me"],
        "sleep_request": [1.5, 3.5],
        "sleep_download": [0.5, 1.8],
        "sleep_item": [2.0, 5.0],
        "cooldown_429_s": [120, 300],
        "notes": "Public channels via t.me/s/<channel> (high-res web photos/videos + post text, hashtags, IDs & timestamps via Playwright Firefox). Private chats/files on web.telegram.org require an authenticated MTProto browser session.",
    },
}

# Todos os 9 adaptadores nativos de Booru / JSON do Dataset-Curation-Tool:
BOORU_SOURCES: dict[str, dict[str, Any]] = {
    "e621": {
        "label": "e621 JSON API",
        "api_url": "https://e621.net/posts.json",
        "site_hosts": ["e621.net"],
        "results_key": "posts",
        "file_url_path": "file.url",
        "tags_mode": "dict_categories",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "page",
        "max_limit": 320,
        "auth_style": "basic_login_apikey",
        "sleep_request": [1.1, 2.2],
        "sleep_download": [0.4, 1.2],
        "notes": "Exige User-Agent descritivo (aplicado automaticamente). Suporta login + api_key.",
    },
    "e926": {
        "label": "e926 JSON API",
        "api_url": "https://e926.net/posts.json",
        "site_hosts": ["e926.net"],
        "results_key": "posts",
        "file_url_path": "file.url",
        "tags_mode": "dict_categories",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "page",
        "max_limit": 320,
        "auth_style": "basic_login_apikey",
        "sleep_request": [1.1, 2.2],
        "sleep_download": [0.4, 1.2],
        "notes": "Espelho SFW do e621 com mesma estrutura JSON.",
    },
    "danbooru": {
        "label": "Danbooru JSON API",
        "api_url": "https://danbooru.donmai.us/posts.json",
        "site_hosts": ["danbooru.donmai.us", "safebooru.donmai.us"],
        "results_key": None,  # retorna lista na raiz
        "file_url_path": "file_url",
        "fallback_url_path": "large_file_url",
        "tags_mode": "danbooru_strings",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "page",
        "max_limit": 100,
        "auth_style": "basic_login_apikey",
        "sleep_request": [1.0, 2.2],
        "sleep_download": [0.4, 1.2],
        "notes": "Buscas anônimas aceitam até 2 tags; use login + api_key para buscas mais amplas.",
    },
    "gelbooru": {
        "label": "Gelbooru DAPI JSON",
        "api_url": "https://gelbooru.com/index.php?page=dapi&s=post&q=index&json=1",
        "site_hosts": ["gelbooru.com"],
        "results_key": "post",
        "file_url_path": "file_url",
        "tags_mode": "space_string",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "pid",
        "page_zero_based": True,
        "max_limit": 100,
        "auth_style": "query_userid_apikey",
        "sleep_request": [1.1, 2.4],
        "sleep_download": [0.4, 1.2],
        "notes": "Aceita user_id + api_key nas credenciais quando exigido pela API.",
    },
    "safebooru": {
        "label": "Safebooru DAPI JSON",
        "api_url": "https://safebooru.org/index.php?page=dapi&s=post&q=index&json=1",
        "site_hosts": ["safebooru.org"],
        "results_key": "post",
        "file_url_path": "file_url",
        "tags_mode": "space_string",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "pid",
        "page_zero_based": True,
        "max_limit": 100,
        "auth_style": "none",
        "sleep_request": [1.0, 2.2],
        "sleep_download": [0.4, 1.2],
        "notes": "DAPI JSON público.",
    },
    "rule34": {
        "label": "Rule34 DAPI JSON",
        "api_url": "https://api.rule34.xxx/index.php?page=dapi&s=post&q=index&json=1",
        "site_hosts": ["rule34.xxx", "api.rule34.xxx"],
        "results_key": "post",
        "file_url_path": "file_url",
        "tags_mode": "space_string",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "pid",
        "page_zero_based": True,
        "max_limit": 100,
        "auth_style": "query_userid_apikey",
        "sleep_request": [1.2, 2.5],
        "sleep_download": [0.5, 1.4],
        "notes": "Suporta user_id + api_key nas credenciais.",
    },
    "konachan": {
        "label": "Konachan JSON API",
        "api_url": "https://konachan.com/post.json",
        "site_hosts": ["konachan.com", "konachan.net"],
        "results_key": None,
        "file_url_path": "file_url",
        "tags_mode": "space_string",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "page",
        "max_limit": 100,
        "auth_style": "none",
        "sleep_request": [1.0, 2.2],
        "sleep_download": [0.4, 1.2],
        "notes": "Moebooru JSON API.",
    },
    "yandere": {
        "label": "Yande.re JSON API",
        "api_url": "https://yande.re/post.json",
        "site_hosts": ["yande.re"],
        "results_key": None,
        "file_url_path": "file_url",
        "tags_mode": "space_string",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "page",
        "max_limit": 100,
        "auth_style": "none",
        "sleep_request": [1.0, 2.2],
        "sleep_download": [0.4, 1.2],
        "notes": "Moebooru JSON API.",
    },
    "generic-json": {
        "label": "Generic JSON Source",
        "api_url": None,
        "site_hosts": [],
        "results_key": "items",
        "file_url_path": "file_url",
        "tags_mode": "space_string",
        "tags_param": "tags",
        "limit_param": "limit",
        "page_param": "page",
        "max_limit": 100,
        "auth_style": "bearer_or_apikey",
        "sleep_request": [1.0, 2.5],
        "sleep_download": [0.4, 1.2],
        "notes": "Fonte JSON customizável: informe api_url, results_key e file_url_path nas opções.",
    },
}

# Registra também cada booru no catálogo de plataformas para rate-limit/cooldown unificados
for _bkey, _bcfg in BOORU_SOURCES.items():
    DEFAULT_PLATFORMS.setdefault(_bkey, {
        "label": _bcfg["label"],
        "engine": "booru",
        "extractor_key": _bkey,
        "auth_recommended": _bcfg["auth_style"] != "none",
        "required_cookies": [],
        "cookie_domains": [f".{h}" for h in _bcfg["site_hosts"]],
        "sleep_request": _bcfg["sleep_request"],
        "sleep_download": _bcfg["sleep_download"],
        "sleep_item": [1.5, 3.5],
        "cooldown_429_s": [90, 240],
        "notes": _bcfg["notes"],
    })

DEFAULT_PLATFORMS["huggingface"] = {
    "label": "Hugging Face Datasets",
    "engine": "huggingface",
    "extractor_key": "huggingface",
    "auth_recommended": False,
    "required_cookies": [],
    "cookie_domains": [".huggingface.co", ".hf.co"],
    "sleep_request": [0.2, 0.6],
    "sleep_download": [0.05, 0.2],
    "sleep_item": [0.5, 1.5],
    "cooldown_429_s": [60, 180],
    "notes": "Public, private, and gated Hugging Face datasets (media files or Parquet shards). Optional HF read token (api_key).",
}

DEFAULT_PLATFORMS["other"] = {
    "label": "Other (gallery-dl 300+ sites)",
    "engine": "gallery-dl",
    "extractor_key": None,
    "auth_recommended": False,
    "required_cookies": [],
    "cookie_domains": [],
    "sleep_request": [1.5, 4.0],
    "sleep_download": [0.8, 2.0],
    "sleep_item": [2.5, 6.0],
    "cooldown_429_s": [120, 300],
    "notes": "Any site supported by gallery-dl.",
}


class PlatformRegistry:
    def __init__(self, config_dir: Path):
        self.file = config_dir / "platforms.yaml"
        self.platforms: dict[str, dict[str, Any]] = copy.deepcopy(DEFAULT_PLATFORMS)
        self.reload()

    def reload(self) -> None:
        base = copy.deepcopy(DEFAULT_PLATFORMS)
        if self.file.exists():
            user = yaml.safe_load(self.file.read_text(encoding="utf-8")) or {}
            for k, v in user.items():
                if isinstance(v, dict):
                    base.setdefault(k, copy.deepcopy(DEFAULT_PLATFORMS["other"]))
                    base[k].update(v)
        self.platforms = base

    def get(self, platform: str) -> dict[str, Any]:
        if platform in self.platforms:
            return self.platforms[platform]
        dyn = copy.deepcopy(self.platforms["other"])
        dyn["label"] = platform.capitalize()
        dyn["extractor_key"] = platform
        return dyn

    def update_platform(self, platform: str, patch: dict[str, Any]) -> dict[str, Any]:
        user: dict[str, Any] = {}
        if self.file.exists():
            user = yaml.safe_load(self.file.read_text(encoding="utf-8")) or {}
        cur = user.get(platform) or {}
        for k in ("sleep_request", "sleep_download", "sleep_item", "cooldown_429_s", "default_max_items", "notes"):
            if k in patch:
                cur[k] = patch[k]
        user[platform] = cur
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(yaml.safe_dump(user, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.reload()
        return self.get(platform)
