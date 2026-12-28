# Collection, Cookies & Anti-Blocking Guide

> ⚠️ **Account Ban Warning:** Using personal accounts, browser cookies, or session tokens for automated web scraping on third-party sites (such as X/Twitter, Instagram, Pixiv, or Reddit) can violate platform Terms of Service and result in temporary locks or **permanent account bans**. Never use an irreplaceable primary account, keep polite rate-limits enabled, and proceed at your own risk.

---

## 1. Link Extraction & Automatic Segmentation

`curator` accepts raw pasted text or uploaded `.txt`, `.csv`, `.json`, and `.html` files via `POST /api/classify` or `POST /api/classify/upload`.

### URL Normalization
Before running any job, tracking query parameters (`utm_*`, `igsh`, `s`, `t`) are stripped and mirror domains are normalized:
- `twitter.com`, `fxtwitter.com`, `vxtwitter.com`, `fixupx.com`, `nitter.*` → `https://x.com/...`
- `ddinstagram.com`, `kkinstagram.com` → `https://www.instagram.com/...`
- `old.reddit.com`, `new.reddit.com`, `np.reddit.com` → `https://www.reddit.com/...`

### Detected Segment Kinds
| Kind | Example URL | Behavior |
| :--- | :--- | :--- |
| `profile` | `https://x.com/artist`, `https://www.instagram.com/artist/`, `https://www.reddit.com/user/u` | Collects creator timeline/gallery (optionally `/media` tab on X to reduce text-only posts) |
| `post` | `https://x.com/u/status/123`, `https://www.instagram.com/p/ABC/` | Collects media + metadata from a single post |
| `thread` | `https://www.reddit.com/r/sub/comments/id/title/` | Collects media from a Reddit submission/thread |
| `subreddit` | `https://www.reddit.com/r/art/` | Collects media posts from a subreddit |
| `stories` / `highlights` | `https://www.instagram.com/stories/user/` | Collects stories/highlights (requires valid session cookies) |
| `tag_search` / `search` | `https://e621.net/posts?tags=wolf+solo`, `booru://danbooru/1girl` | Paginated tag/query search |
| `collection` | `https://x.com/i/bookmarks`, `https://x.com/i/lists/123` | Authenticated user lists/bookmarks |

Any unrecognized domain is automatically probed against `gallery_dl.extractor.find()` to leverage all 300+ `gallery-dl` extractors.

---

## 2. Supported Native Booru & JSON Adapters

In addition to `gallery-dl`, `curator` ships 9 native JSON adapters (compatible with Dataset-Curation-Tool):

1. **e621 JSON API** (`e621`) — `https://e621.net/posts.json` (supports HTTP Basic `username` + `api_key`, preserves categorized tags)
2. **e926 JSON API** (`e926`) — `https://e926.net/posts.json`
3. **Danbooru JSON API** (`danbooru`) — `https://danbooru.donmai.us/posts.json` (supports `username` + `api_key`; note anonymous queries are capped at 2 tags by Danbooru)
4. **Gelbooru DAPI JSON** (`gelbooru`) — `https://gelbooru.com/index.php?page=dapi&s=post&q=index&json=1` (supports `user_id` + `api_key`)
5. **Safebooru DAPI JSON** (`safebooru`) — `https://safebooru.org/index.php?page=dapi&s=post&q=index&json=1`
6. **Rule34 DAPI JSON** (`rule34`) — `https://api.rule34.xxx/index.php?page=dapi&s=post&q=index&json=1` (supports `user_id` + `api_key`)
7. **Konachan JSON API** (`konachan`) — `https://konachan.com/post.json`
8. **Yande.re JSON API** (`yandere`) — `https://yande.re/post.json`
9. **Generic JSON Source** (`generic-json`) — Custom `api_url`, `results_key`, and `file_url_path`

All booru adapters write both `.txt` tag sidecars and `.json` metadata sidecars and record post IDs in `booru_archive` for fast incremental runs.

---

## 3. Managing Cookies & Session Credentials Safely

Credentials are stored in `workspace/secrets/cookies/<platform>/` with `0600` file permissions, and secret values are never returned in API responses.

### Supported Formats
- **Netscape `cookies.txt`**: Exported by browser extensions such as *cookies.txt* or *Get cookies.txt LOCALLY*.
- **JSON Cookie Array**: Exported by *Cookie-Editor* (`[{"domain": ".x.com", "name": "auth_token", ...}]`). `curator` automatically converts JSON exports into Netscape format on save.
- **Browser Profile**: Passes `--cookies-from-browser <firefox|chromium|chrome|brave>` directly to `gallery-dl`.
- **API Keys**: Username / User ID + API Key for Booru and custom JSON APIs.

### Validation & Automatic Rotation
- Platform-critical cookies are checked automatically on save (`auth_token` + `ct0` for X, `sessionid` for Instagram, `PHPSESSID` for Pixiv, `a` + `b` for FurAffinity), along with expiration timestamps.
- You can register multiple profiles per platform with different **Priority** numbers (lower runs first, e.g. `10`, `20`).
- If a profile returns `401 Unauthorized` / `login_required`, `curator` marks it `expired` and automatically retries with the next enabled profile. If none remain, the item enters `needs_action` and raises a UI alert.

---

## 4. Anti-Blocking Policies & Error Handling

| Condition | Detection | Automatic Response |
| :--- | :--- | :--- |
| **Normal Scraping** | Active job | Max **1 concurrent worker per platform** + uniform random sleep `[min, max]` between HTTP requests, media downloads, and job items |
| **HTTP 429 / Rate Limit** | `429 Too Many Requests` / `rate limit` | Sets a randomized platform cooldown (`cooldown_429_s`, e.g. 180–420s on X, 300–900s on Instagram), raises a warning alert, and reschedules the item |
| **Expired Cookie / Auth Required** | `401`, `login_required`, `cookies expired` | Rotates to next credential profile; if none available, sets item to `needs_action` and alerts user |
| **CAPTCHA / Security Checkpoint** | `challenge_required`, `checkpoint_required`, `turnstile`, `recaptcha`, `arkose` | **Pauses the entire platform immediately**, saves diagnostic output in `workspace/captures/<job_id>/`, and alerts the user. **Never attempts to solve or bypass challenges** |
| **HTTP 404 / Deleted Content** | `404 Not Found` | Marks only that item as failed without penalizing or pausing the platform |

To customize delays per platform, edit `workspace/config/platforms.yaml` or update via `PATCH /api/platforms/{platform}`.
