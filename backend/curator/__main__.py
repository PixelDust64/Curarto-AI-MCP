"""Ponto de entrada CLI & Headless do curator:

Modos suportados:
  - Servidor Web/API (padrão):
      python -m curator --host 127.0.0.1 --port 7870
      python -m curator serve --host 127.0.0.1 --port 7870
  - Diagnóstico Headless em JSON:
      python -m curator status [--workspace DIR]
  - Classificação/Segmentação Headless em JSON:
      python -m curator classify "https://x.com/artist https://www.pexels.com/search/cat/"
  - Coleta Headless sem UI (para scripts, CI e agentes):
      python -m curator collect --url https://www.pexels.com/search/cat/ --max-items 5 --delay 1.0-2.0 --wait
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any


def _parse_delay(spec: str | None) -> list[float] | None:
    if not spec:
        return None
    s = spec.strip()
    if s in ("0", "0s"):
        return [0.0, 0.0]
    if "-" in s:
        a, b = s.split("-", 1)
        lo = max(0.0, float(a))
        hi = max(lo, float(b))
        return [lo, hi]
    val = max(0.0, float(s))
    return [val, val]


def _cmd_serve(args: argparse.Namespace) -> int:
    import socket
    import uvicorn

    if args.host == "0.0.0.0":
        print(f"==> curator available locally at http://127.0.0.1:{args.port}")
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            lan_ip = s.getsockname()[0]
            s.close()
            if lan_ip and not lan_ip.startswith("127."):
                print(f"==> curator available on LAN at http://{lan_ip}:{args.port}")
        except Exception:
            pass
        open_url = f"http://127.0.0.1:{args.port}"
    else:
        open_url = f"http://{args.host}:{args.port}"
        print(f"==> curator available at {open_url}")
    if args.open_browser:
        webbrowser.open(open_url)
    uvicorn.run("curator.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from . import __version__, hardware
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    counts = ctx.db.one(
        """
        SELECT
          (SELECT COUNT(*) FROM assets WHERE status='active') AS assets,
          (SELECT COUNT(*) FROM jobs) AS total_jobs,
          (SELECT COUNT(*) FROM alerts WHERE resolved=0) AS open_alerts
        """
    ) or {}
    payload: dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "workspace": str(ctx.ws.root),
        "library": str(ctx.ws.library),
        "db": str(ctx.settings.db_path),
        "counts": counts,
        "tools": ctx.updater.status(),
        "hardware": hardware.detect(ctx.cached_bench()),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_classify(args: argparse.Namespace) -> int:
    from .collect.classifier import classify_many, extract_raw_urls

    raw_chunks = list(args.inputs or [])
    if args.file:
        raw_chunks.append(Path(args.file).read_text(encoding="utf-8", errors="replace"))
    urls = extract_raw_urls("\n".join(raw_chunks), args.file or "")
    print(json.dumps(classify_many(urls), indent=2, ensure_ascii=False))
    return 0


def _cmd_collect(args: argparse.Namespace) -> int:
    from .app import Container
    from .collect.classifier import extract_raw_urls

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    urls = list(args.url or [])
    if args.file:
        urls.extend(extract_raw_urls(Path(args.file).read_text(encoding="utf-8", errors="replace"), args.file))

    opts: dict[str, Any] = {
        "max_items": args.max_items,
        "use_archive": not args.no_archive,
        "x_media_only": not args.include_x_text,
    }
    delay = _parse_delay(args.delay)
    if delay is not None:
        opts["sleep_request"] = delay

    ctx.jobs.start()
    try:
        job = ctx.jobs.create_collect_job(name=args.name or "Headless CLI Collect", urls=urls, options=opts)
        job_id = job["id"]
        if not args.wait:
            print(json.dumps({"queued": True, "job": job}, indent=2, ensure_ascii=False))
            return 0

        deadline = time.time() + args.timeout if args.timeout > 0 else None
        while True:
            cur = ctx.jobs.get_job(job_id)
            if cur["status"] in ("completed", "failed", "cancelled", "needs_action", "paused"):
                print(json.dumps(cur, indent=2, ensure_ascii=False))
                return 0 if cur["status"] == "completed" else 2
            if deadline and time.time() > deadline:
                ctx.jobs.pause_job(job_id)
                print(json.dumps({"timeout": True, "job": ctx.jobs.get_job(job_id)}, indent=2, ensure_ascii=False))
                return 3
            time.sleep(0.5)
    finally:
        ctx.jobs.stop()


def _cmd_mcp(args: argparse.Namespace) -> int:
    import logging
    import os

    os.environ.setdefault("CURATOR_SKIP_TOOL_UPDATE", "1")
    if args.transport == "stdio":
        # Keep stdout strictly reserved for JSON-RPC frames over stdio.
        logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)

    from .mcp_server import build_mcp_server

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    mcp = build_mcp_server(ws_path)
    if args.transport in ("http", "streamable-http", "sse"):
        mcp.run(transport=args.transport, host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")
    return 0


def _cmd_model(args: argparse.Namespace) -> int:
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    if args.model_id == "list":
        print(json.dumps({"models": ctx.model_runner.list_models()}, indent=2, ensure_ascii=False))
        return 0
    res = ctx.model_runner.invoke(
        args.model_id,
        asset_id=args.asset_id,
        path=args.path or None,
        device=args.device,
        limit=args.limit,
        recursive=args.recursive,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def _cmd_selftest(args: argparse.Namespace) -> int:
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    res = ctx.model_runner.selftest(mode=args.mode, model_ids=args.models or None, device=args.device)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def _cmd_vision(args: argparse.Namespace) -> int:
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    res = ctx.multimodal.classify_asset(
        asset_id=args.asset_id,
        path=args.path or None,
        dataset_profile=args.profile,
        enable_hydra=not args.no_hydra,
        enable_spatial_routing=not args.no_spatial,
        enable_smart_crop=not args.no_smart_crop,
        enable_vlm_arbitration=args.vlm,
        use_resident_pool=not args.subprocess,
        device=args.device,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_eval_splits(args: argparse.Namespace) -> int:
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    res = ctx.eval_gt.build_splits(
        total_sample_clusters=args.total_clusters,
        phash_threshold=args.phash_threshold,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_smart_crop(args: argparse.Namespace) -> int:
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    if args.action == "propose":
        target = ctx.model_runner.resolve_target_path(asset_id=args.asset_id, path=args.path or None)
        res = ctx.regions.propose_smart_crop(target, min_crop_px=args.min_crop_px, use_sam_hq=args.sam_hq)
    elif args.action == "rollback":
        if args.asset_id is None:
            raise ValueError("--asset-id is required for rollback")
        res = ctx.lineage.rollback_version(asset_id=args.asset_id, target_sha256=args.target_sha256)
    else:
        if args.asset_id is None:
            raise ValueError("--asset-id is required for approve/reject/keep_original")
        res = ctx.lineage.decide_smart_crop_review(asset_id=args.asset_id, action=args.action, resolved_by="cli")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_upscale(args: argparse.Namespace) -> int:
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    target = ctx.model_runner.resolve_target_path(asset_id=args.asset_id, path=args.path or None)
    out_dir = Path(args.output_dir).expanduser() if args.output_dir else None
    res = ctx.upscaler.upscale_image(
        target,
        engine=args.engine,
        scale=args.scale,
        resize_x=args.resize_x,
        resize_y=args.resize_y,
        sharpness=args.sharpness,
        color_boost=args.color_boost,
        output_dir=out_dir,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_metagroup(args: argparse.Namespace) -> int:
    from .app import Container

    ws_path = Path(args.workspace).resolve() if args.workspace else None
    ctx = Container(ws_path)
    pids = [p.strip() for p in (args.presets or "").split(",") if p.strip()] or None
    if args.mode == "presets":
        res = ctx.metagroups.list_presets()
    elif args.mode == "query":
        res = ctx.metagroups.query(
            preset_id=args.preset or None,
            preset_ids=pids,
            combine_mode=args.combine,
            rule_text=args.rule or None,
            limit=args.limit,
        )
    else:
        res = ctx.metagroups.apply_action(
            action=args.action,
            preset_id=args.preset or None,
            preset_ids=pids,
            combine_mode=args.combine,
            rule_text=args.rule or None,
            max_items=args.limit,
            dry_run=args.dry_run,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    known_subcommands = {"serve", "status", "classify", "collect", "mcp", "model", "selftest", "vision", "eval-splits", "smart-crop", "upscale", "metagroup"}

    # Retrocompatibilidade: `python -m curator --host ... --port ...` assume `serve`
    if not raw_args or (raw_args[0].startswith("-") and raw_args[0] not in ("-h", "--help")):
        raw_args = ["serve", *raw_args]

    ap = argparse.ArgumentParser(description="curator — headless CLI & web server")
    sub = ap.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start FastAPI + SPA server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7870)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.add_argument("--open-browser", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    p_status = sub.add_parser("status", help="Output headless system/workspace/hardware JSON status")
    p_status.add_argument("--workspace", default="")
    p_status.set_defaults(func=_cmd_status)

    p_cls = sub.add_parser("classify", help="Extract and segment URLs into JSON")
    p_cls.add_argument("inputs", nargs="*", help="Raw text or URLs")
    p_cls.add_argument("-f", "--file", default="", help="Optional input file (.txt/.csv/.json/.html)")
    p_cls.set_defaults(func=_cmd_classify)

    p_col = sub.add_parser("collect", help="Run a headless collection job")
    p_col.add_argument("-u", "--url", action="append", default=[], help="Target URL (repeatable)")
    p_col.add_argument("-f", "--file", default="", help="File containing URLs")
    p_col.add_argument("--name", default="", help="Job name")
    p_col.add_argument("--max-items", type=int, default=50)
    p_col.add_argument("--delay", default="", help="Request jitter, e.g. 0, 0.5-1.5, 1.0-2.0")
    p_col.add_argument("--no-archive", action="store_true")
    p_col.add_argument("--include-x-text", action="store_true")
    p_col.add_argument("--wait", action="store_true", help="Wait until job reaches a terminal or human-gate state")
    p_col.add_argument("--timeout", type=int, default=0, help="Max wait seconds when --wait is enabled (0 = no timeout)")
    p_col.add_argument("--workspace", default="")
    p_col.set_defaults(func=_cmd_collect)

    p_mcp = sub.add_parser("mcp", help="Start CuratorAI MCP server (stdio or http)")
    p_mcp.add_argument("--transport", default="stdio", choices=["stdio", "http", "streamable-http", "sse"])
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=7871)
    p_mcp.add_argument("--workspace", default="")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_mod = sub.add_parser("model", help="List or invoke a vision model in JSON ('list' or model_id)")
    p_mod.add_argument("model_id", help="'list' or model ID (e.g. aesthetic-quality, wd-v3-onnx, rapidocr)")
    p_mod.add_argument("--path", default="", help="Target image or folder path")
    p_mod.add_argument("--asset-id", type=int, default=None, help="Target Library asset_id")
    p_mod.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_mod.add_argument("--limit", type=int, default=0)
    p_mod.add_argument("-r", "--recursive", action="store_true")
    p_mod.add_argument("--workspace", default="")
    p_mod.set_defaults(func=_cmd_model)

    p_st = sub.add_parser("selftest", help="Run automated model & endpoint readiness self-test")
    p_st.add_argument("--mode", default="check", choices=["check", "infer"])
    p_st.add_argument("--models", nargs="*", default=[])
    p_st.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_st.add_argument("--workspace", default="")
    p_st.set_defaults(func=_cmd_selftest)

    p_vis = sub.add_parser("vision", help="Classify an image across 5 independent axes via the conditional multimodal DAG")
    p_vis.add_argument("--path", default="")
    p_vis.add_argument("--asset-id", type=int, default=None)
    p_vis.add_argument("--profile", default="illustration_2d")
    p_vis.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_vis.add_argument("--no-hydra", action="store_true")
    p_vis.add_argument("--no-spatial", action="store_true")
    p_vis.add_argument("--no-smart-crop", action="store_true")
    p_vis.add_argument("--vlm", action="store_true")
    p_vis.add_argument("--subprocess", action="store_true")
    p_vis.add_argument("--workspace", default="")
    p_vis.set_defaults(func=_cmd_vision)

    p_es = sub.add_parser("eval-splits", help="Build anti-leakage stratified Calibration & Blind Hold-out splits")
    p_es.add_argument("--total-clusters", type=int, default=300)
    p_es.add_argument("--phash-threshold", type=int, default=8)
    p_es.add_argument("--seed", type=int, default=2026)
    p_es.add_argument("--workspace", default="")
    p_es.set_defaults(func=_cmd_eval_splits)

    p_sc = sub.add_parser("smart-crop", help="Propose, approve, reject, keep_original, or rollback a Smart Crop")
    p_sc.add_argument("action", choices=["propose", "approve", "keep_original", "reject", "rollback"])
    p_sc.add_argument("--path", default="")
    p_sc.add_argument("--asset-id", type=int, default=None)
    p_sc.add_argument("--min-crop-px", type=int, default=512)
    p_sc.add_argument("--sam-hq", action="store_true")
    p_sc.add_argument("--target-sha256", default="")
    p_sc.add_argument("--workspace", default="")
    p_sc.set_defaults(func=_cmd_smart_crop)

    p_up = sub.add_parser("upscale", help="Upscale an image (auto | fsr-vulkan-placebo | fsr-cas-cpu | fsr-1.0)")
    p_up.add_argument("--path", default="")
    p_up.add_argument("--asset-id", type=int, default=None)
    p_up.add_argument("--engine", default="auto")
    p_up.add_argument("--scale", type=float, default=2.0)
    p_up.add_argument("--resize-x", type=int, default=None)
    p_up.add_argument("--resize-y", type=int, default=None)
    p_up.add_argument("--sharpness", type=float, default=1.0)
    p_up.add_argument("--color-boost", action="store_true")
    p_up.add_argument("--output-dir", default="")
    p_up.add_argument("--workspace", default="")
    p_up.set_defaults(func=_cmd_upscale)

    p_mg = sub.add_parser("metagroup", help="Query, combine, or apply batch actions on metagroups")
    p_mg.add_argument("mode", choices=["presets", "query", "apply"])
    p_mg.add_argument("--preset", default="")
    p_mg.add_argument("--presets", default="", help="Comma-separated preset/rule IDs to combine")
    p_mg.add_argument("--combine", default="AND", choices=["AND", "OR"])
    p_mg.add_argument("--rule", default="")
    p_mg.add_argument("--action", default="send_to_review")
    p_mg.add_argument("--dry-run", action="store_true")
    p_mg.add_argument("--limit", type=int, default=200)
    p_mg.add_argument("--workspace", default="")
    p_mg.set_defaults(func=_cmd_metagroup)

    parsed = ap.parse_args(raw_args if raw_args[0] in known_subcommands or raw_args[0] in ("-h", "--help") else ["serve", *raw_args])
    return int(parsed.func(parsed) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
