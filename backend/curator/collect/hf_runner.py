"""Native Hugging Face Datasets collector (`engine = "huggingface"`).

Supports:
- Public, private, and gated Hugging Face dataset URLs (`huggingface.co/datasets/<owner>/<repo>`
  or `hf.co/datasets/<owner>/<repo>`, including optional `/tree/<rev>/<subpath>`).
- Optional read token (`hf_...`) stored as `api_key` in `CredentialManager`.
- Direct media files (`.jpg`, `.png`, `.webp`, `.gif`, `.mp4`, etc.) with matching `.txt`/`.json` sidecars.
- Parquet shards (`.parquet`), extracting embedded image bytes (`image`/`img`/`jpg`/`png`/`bytes` columns)
  plus text/caption/tag metadata sidecars without downloading the entire repo when `max_items` is set.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from ..config import Settings
from ..ingest import Ingestor, safe_segment
from ..workspace import Workspace
from .block_detector import FailureDiagnosis
from .gallery_dl_runner import RunResult

MEDIA_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif", ".tiff", ".tif",
    ".mp4", ".webm", ".mkv", ".mov",
}
IMAGE_COLUMN_CANDIDATES = ("image", "img", "jpg", "jpeg", "png", "webp", "bytes", "file", "data")
TEXT_COLUMN_CANDIDATES = ("caption", "text", "prompt", "tags", "description", "label", "title")


def parse_hf_dataset_url(url: str, fallback_identifier: str = "") -> dict[str, str | None]:
    """Extract repo_id, revision, and subpath from a Hugging Face dataset URL."""
    p = urlparse(url.strip())
    parts = [seg for seg in (p.path or "").split("/") if seg]
    repo_id = fallback_identifier or None
    revision: str | None = None
    subpath: str | None = None

    if len(parts) >= 3 and parts[0] == "datasets":
        repo_id = f"{parts[1]}/{parts[2]}"
        if len(parts) >= 5 and parts[3] in ("tree", "blob", "resolve"):
            revision = parts[4]
            if len(parts) > 5:
                subpath = "/".join(parts[5:])

    return {"repo_id": repo_id, "revision": revision, "subpath": subpath}


def _diagnose_hf_exception(exc: Exception, repo_id: str, has_token: bool) -> FailureDiagnosis:
    msg = str(exc)
    low = msg.lower()
    if "401" in low or "unauthorized" in low or "invalid user token" in low:
        return FailureDiagnosis(
            kind="auth",
            pause_platform=False,
            rotate_credential=has_token,
            retryable=has_token,
            summary=f"Hugging Face authentication failed for {repo_id}: {msg[:200]}",
        )
    if "403" in low or "gated" in low or "forbidden" in low:
        return FailureDiagnosis(
            kind="forbidden",
            pause_platform=False,
            rotate_credential=has_token,
            retryable=False,
            summary=(
                f"Access denied / gated dataset '{repo_id}'. "
                "Accept the dataset terms on huggingface.co or configure a valid HF read token."
            ),
        )
    if "429" in low or "too many requests" in low or "rate limit" in low:
        return FailureDiagnosis(
            kind="rate_limit",
            pause_platform=False,
            rotate_credential=False,
            retryable=True,
            summary=f"Hugging Face rate limit (429) for {repo_id}: {msg[:180]}",
        )
    if "404" in low or "not found" in low or "repositorynotfound" in low:
        hint = " (or private repo requiring an HF read token)" if not has_token else ""
        return FailureDiagnosis(
            kind="not_found",
            pause_platform=False,
            rotate_credential=False,
            retryable=False,
            summary=f"Hugging Face dataset '{repo_id}' not found{hint}.",
        )
    return FailureDiagnosis(
        kind="transient",
        pause_platform=False,
        rotate_credential=False,
        retryable=True,
        summary=f"Hugging Face error for {repo_id}: {msg[:220]}",
    )


def _guess_image_ext(raw_bytes: bytes, path_hint: str | None = None) -> str:
    if path_hint:
        suf = Path(path_hint).suffix.lower()
        if suf in MEDIA_EXTS:
            return suf
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
        return ".webp"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    return ".png"


def _extract_image_payload(val: Any) -> tuple[bytes | None, str | None]:
    if isinstance(val, dict):
        b = val.get("bytes")
        p = val.get("path")
        if isinstance(b, (bytes, bytearray, memoryview)):
            return bytes(b), str(p) if p else None
    elif isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val), None
    return None, None


def run_huggingface_item(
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
    """Download media files or Parquet-embedded images from a Hugging Face dataset."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        return RunResult(
            ok=False, downloaded=0, duplicates=0, skipped=0,
            diagnosis=FailureDiagnosis(
                kind="unknown", pause_platform=False, rotate_credential=False, retryable=False,
                summary=f"huggingface_hub not installed: {exc}",
            ),
        )

    item_id = int(item["id"])
    parsed = parse_hf_dataset_url(str(item.get("normalized_url") or item.get("raw_url") or ""), str(item.get("identifier") or ""))
    repo_id = parsed["repo_id"]
    if not repo_id or "/" not in repo_id:
        return RunResult(
            ok=False, downloaded=0, duplicates=0, skipped=0,
            diagnosis=FailureDiagnosis(
                kind="not_found", pause_platform=False, rotate_credential=False, retryable=False,
                summary=f"Invalid Hugging Face dataset URL/identifier: {item.get('normalized_url')}",
            ),
        )

    revision = parsed["revision"]
    subpath = parsed["subpath"]
    cred_data = (credential or {}).get("data") or {}
    token = (cred_data.get("api_key") or "").strip() or None

    raw_max = options.get("max_items")
    max_items = 500 if raw_max is None else int(raw_max)
    if max_items <= 0:
        max_items = 1_000_000

    api = HfApi(token=token)
    auth_label = "authenticated" if token else "anonymous"
    log_cb("info", f"[Hugging Face] Listing dataset '{repo_id}' ({auth_label})...")

    try:
        tree = list(
            api.list_repo_tree(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                path_in_repo=subpath,
                recursive=True,
            )
        )
    except Exception as exc:
        diag = _diagnose_hf_exception(exc, repo_id, has_token=bool(token))
        log_cb("error", f"[Hugging Face] {diag.summary}")
        return RunResult(ok=False, downloaded=0, duplicates=0, skipped=0, diagnosis=diag)

    all_paths = [getattr(entry, "path", "") for entry in tree if hasattr(entry, "size") and getattr(entry, "path", "")]
    path_set = set(all_paths)
    media_paths = sorted(p for p in all_paths if Path(p).suffix.lower() in MEDIA_EXTS)
    parquet_paths = sorted(p for p in all_paths if Path(p).suffix.lower() == ".parquet")

    if not media_paths and not parquet_paths:
        log_cb("warning", f"[Hugging Face] No media or Parquet files found in '{repo_id}'.")
        return RunResult(ok=True, downloaded=0, duplicates=0, skipped=0)

    staging_dir = ws.job_dir("sandbox", job_id) / f"item_{item_id}_hf"
    staging_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = staging_dir / "_hf_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    total_new = 0
    total_dup = 0
    total_skipped = 0
    collected = 0
    batch_idx = 0

    def _flush_batch(batch_dir: Path) -> None:
        nonlocal total_new, total_dup
        if not any(batch_dir.iterdir()):
            return
        ing = ingestor.ingest_staging_dir(
            batch_dir,
            platform="huggingface",
            source_url=str(item.get("normalized_url") or ""),
            job_id=job_id,
            item_id=item_id,
            image_options=options.get("image_optimization"),
        )
        total_new += ing["new_assets"]
        total_dup += ing["duplicate_assets"]
        if progress_cb and ing["new_assets"] > 0:
            progress_cb(ing["new_assets"], 0)
        log_cb("info", f"[Hugging Face] Batch {batch_idx}: +{ing['new_assets']} new ({total_new} total)...")

    # 1. Direct media files in repository
    if media_paths:
        batch_idx += 1
        batch_dir = staging_dir / f"b_{batch_idx}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        in_batch = 0

        for rel_path in media_paths:
            if cancel_event.is_set() or collected >= max_items:
                break
            try:
                local_file = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=rel_path,
                        repo_type="dataset",
                        revision=revision,
                        token=token,
                        local_dir=str(hf_cache_dir),
                    )
                )
            except Exception as exc:
                diag = _diagnose_hf_exception(exc, repo_id, has_token=bool(token))
                if diag.kind in ("auth", "forbidden", "rate_limit"):
                    return RunResult(ok=False, downloaded=total_new, duplicates=total_dup, skipped=total_skipped, diagnosis=diag)
                total_skipped += 1
                continue

            stem = safe_segment(Path(rel_path).with_suffix("").as_posix().replace("/", "_"), f"hf_{collected}")
            dst_media = batch_dir / f"{stem}{local_file.suffix.lower()}"
            dst_media.write_bytes(local_file.read_bytes())

            # Optional matching .txt sidecar
            txt_rel = str(Path(rel_path).with_suffix(".txt"))
            if txt_rel in path_set:
                try:
                    txt_local = Path(
                        hf_hub_download(
                            repo_id=repo_id, filename=txt_rel, repo_type="dataset",
                            revision=revision, token=token, local_dir=str(hf_cache_dir),
                        )
                    )
                    dst_media.with_suffix(".txt").write_text(txt_local.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                except Exception:
                    pass

            meta_out = {
                "repo_id": repo_id,
                "path_in_repo": rel_path,
                "revision": revision or "main",
                "source_url": item.get("normalized_url"),
            }
            Path(str(dst_media) + ".json").write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")

            collected += 1
            in_batch += 1
            if in_batch >= 50:
                _flush_batch(batch_dir)
                batch_idx += 1
                batch_dir = staging_dir / f"b_{batch_idx}"
                batch_dir.mkdir(parents=True, exist_ok=True)
                in_batch = 0

        if in_batch > 0:
            _flush_batch(batch_dir)

    # 2. Parquet shards (embedded images + caption/tag columns)
    if parquet_paths and collected < max_items and not cancel_event.is_set():
        import pyarrow.parquet as pq

        for pq_rel in parquet_paths:
            if cancel_event.is_set() or collected >= max_items:
                break
            try:
                pq_local = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=pq_rel,
                        repo_type="dataset",
                        revision=revision,
                        token=token,
                        local_dir=str(hf_cache_dir),
                    )
                )
            except Exception as exc:
                diag = _diagnose_hf_exception(exc, repo_id, has_token=bool(token))
                if diag.kind in ("auth", "forbidden", "rate_limit"):
                    return RunResult(ok=False, downloaded=total_new, duplicates=total_dup, skipped=total_skipped, diagnosis=diag)
                total_skipped += 1
                continue

            try:
                pf = pq.ParquetFile(pq_local)
                col_names = list(pf.schema_arrow.names)
                img_col = next((c for c in IMAGE_COLUMN_CANDIDATES if c in col_names), None)
                if not img_col:
                    continue
                text_cols = [c for c in TEXT_COLUMN_CANDIDATES if c in col_names]
                meta_cols = [c for c in col_names if c != img_col]

                batch_idx += 1
                batch_dir = staging_dir / f"b_{batch_idx}"
                batch_dir.mkdir(parents=True, exist_ok=True)
                in_batch = 0

                for rb in pf.iter_batches(batch_size=100):
                    if cancel_event.is_set() or collected >= max_items:
                        break
                    rows = rb.to_pylist()
                    for row in rows:
                        if cancel_event.is_set() or collected >= max_items:
                            break
                        raw_bytes, path_hint = _extract_image_payload(row.get(img_col))
                        if not raw_bytes:
                            total_skipped += 1
                            continue
                        ext = _guess_image_ext(raw_bytes, path_hint)
                        stem = safe_segment(f"{Path(pq_rel).stem}_{collected}", f"row_{collected}")
                        dst_media = batch_dir / f"{stem}{ext}"
                        dst_media.write_bytes(raw_bytes)

                        caption_val = next((row.get(tc) for tc in text_cols if row.get(tc)), None)
                        if caption_val is not None:
                            txt_str = ", ".join(str(x) for x in caption_val) if isinstance(caption_val, list) else str(caption_val)
                            if txt_str.strip():
                                dst_media.with_suffix(".txt").write_text(txt_str.strip(), encoding="utf-8")

                        meta_out = {
                            "repo_id": repo_id,
                            "parquet_shard": pq_rel,
                            "source_url": item.get("normalized_url"),
                        }
                        for mc in meta_cols:
                            v = row.get(mc)
                            if isinstance(v, (str, int, float, bool, list)) or v is None:
                                meta_out[mc] = v
                        Path(str(dst_media) + ".json").write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")

                        collected += 1
                        in_batch += 1
                        if in_batch >= 50:
                            _flush_batch(batch_dir)
                            batch_idx += 1
                            batch_dir = staging_dir / f"b_{batch_idx}"
                            batch_dir.mkdir(parents=True, exist_ok=True)
                            in_batch = 0

                if in_batch > 0:
                    _flush_batch(batch_dir)
            finally:
                pq_local.unlink(missing_ok=True)

    if cancel_event.is_set():
        return RunResult(False, total_new, total_dup, total_skipped)

    log_cb("info", f"[Hugging Face] Completed '{repo_id}': +{total_new} new, {total_dup} duplicates, {total_skipped} skipped.")
    return RunResult(True, total_new, total_dup, total_skipped)
