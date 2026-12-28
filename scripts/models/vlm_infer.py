#!/usr/bin/env python3
"""Standalone CLI endpoint for VLM analysis using configured Curator providers (LM Studio / BeaverAI)."""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, base_parser, collect_images, emit_output


def main() -> int:
    ap = base_parser("Run configured VLM provider (LM Studio / BeaverAI / OpenAI-compatible) on image(s)")
    ap.add_argument("--provider", default="", help="Provider ID or substring (default: first enabled vision provider)")
    ap.add_argument("--model", default="", help="Override model_id")
    ap.add_argument(
        "--prompt",
        default="Describe this image concisely and classify its visual category and relevance for an illustration dataset.",
        help="User prompt sent along with each image",
    )
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    import httpx
    import yaml
    from PIL import Image

    prov_file = ROOT / "workspace" / "config" / "external_providers.yaml"
    if not prov_file.is_file():
        print(f"Providers config not found: {prov_file}", file=sys.stderr)
        return 1

    provs = [p for p in (yaml.safe_load(prov_file.read_text(encoding="utf-8")) or []) if p.get("enabled", True)]
    if args.provider:
        q = args.provider.lower()
        provs = [p for p in provs if q in str(p.get("id", "")).lower() or q in str(p.get("name", "")).lower() or q in str(p.get("provider_type", "")).lower()]
    if not provs:
        print("No matching enabled VLM provider found.", file=sys.stderr)
        return 1

    target = provs[0]
    base_url = str(target.get("base_url") or "").rstrip("/")
    model_id = args.model.strip() or str(target.get("model_id") or "local-model")
    api_key = str(target.get("api_key") or "").strip()

    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    results = []
    with httpx.Client(timeout=90.0) as client:
        for img_path in images:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((768, 768))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            resp = client.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json={
                    "model": model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": args.prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        }
                    ],
                    "reasoning_effort": "none",
                    "max_tokens": args.max_tokens,
                    "temperature": 0.1,
                },
            )
            if resp.status_code >= 400:
                results.append({"file": str(img_path), "ok": False, "provider": target.get("name"), "error": f"HTTP {resp.status_code}: {resp.text[:200]}"})
                continue
            body = resp.json()
            msg = ((body.get("choices") or [{}])[0].get("message") or {})
            text = str(msg.get("content") or "").strip() or str(msg.get("reasoning_content") or "").strip()
            results.append({
                "file": str(img_path),
                "ok": True,
                "provider": target.get("name"),
                "model": body.get("model") or model_id,
                "response": text,
            })

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
