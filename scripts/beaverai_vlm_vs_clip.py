#!/usr/bin/env python3
"""Run BeaverAI Gemma-4 VLM analysis + SigLIP2/CLIP zero-shot classification on
workspace/sandbox/prefly_by_category/ and compute agreement metrics.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "workspace" / "sandbox" / "prefly_by_category"
PROVIDERS_FILE = ROOT / "workspace" / "config" / "external_providers.yaml"
OUT_VLM = ROOT / "workspace" / "state" / "beaverai_prefly_vlm_analysis.json"
OUT_REPORT = ROOT / "workspace" / "state" / "beaverai_vs_clip_report.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VISUAL_CATEGORIES = [
    "Ilustração",
    "Fotografia",
    "Screenshot",
    "Meme",
    "Gráfico",
    "Quadrinho",
    "Renderização 3D",
    "Documento",
    "Outros",
]
CLIP_PROMPTS = {
    "Ilustração": "a digital illustration, anime drawing, or furry artwork",
    "Fotografia": "a real-world photograph taken with a camera",
    "Screenshot": "a computer or mobile phone UI screenshot",
    "Meme": "an internet meme or shitpost image with funny caption text",
    "Gráfico": "a chart, graph, infographic, or data diagram",
    "Quadrinho": "a comic strip or manga page with panels and speech bubbles",
    "Renderização 3D": "a 3D CGI render or 3D modeled character",
    "Documento": "a scanned document, receipt, currency, coin photo, or text page",
    "Outros": "an abstract pattern, texture, or miscellaneous image",
}

DEFAULT_FALLBACK_MODELS = [
    "blue/DeepSeek-V4.1-Flash",
    "iamroot/vllm8000-reasoning/GLM-Steam-320B-A18B-v2",
    "iamroot/vllm8002-vision/Qwen4-35B-A3B-Heavy-Deckard",
    "tokenchange.io/nemochonk-nano-preview",
    "fermuch/Muse-Glimmer-1.5-30B",
    "Faust0151/Amuse-Glummer-30B-v1g-Q8_0",
    "drummer/Amuse-Glummer-30B-v1h",
    "caetydid/gemma-4-31b-g32",
    "AgnesTachyon/gemma-4-26b-a4b",
]

VLM_PROMPT = (
    "Analise esta imagem para curadoria de dataset de treino de arte/ilustração.\n"
    "Categorias visuais válidas: Ilustração, Fotografia, Screenshot, Meme, Gráfico, Quadrinho, Renderização 3D, Documento, Outros.\n"
    "Relevância válida: Relevante, Potencialmente relevante, Não relevante, Incerto.\n"
    "Observação: fotos de moedas, notas, recibos ou textos formais podem ser classificadas como Documento.\n"
    "Responda APENAS um JSON válido com estas chaves:\n"
    '{"visual_categories_ranked": ["<top1>", "<top2>", "<top3>"], '
    '"dataset_relevance": "<Relevante|Potencialmente relevante|Não relevante|Incerto>", '
    '"relevance_score": 0.85, "reason": "<breve justificativa>"}'
)


def _load_beaverai_key() -> str:
    if not PROVIDERS_FILE.exists():
        return ""
    provs = yaml.safe_load(PROVIDERS_FILE.read_text(encoding="utf-8")) or []
    for p in provs:
        if "beaverai" in str(p.get("base_url") or ""):
            return str(p.get("api_key") or "").strip()
    return ""


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
    t = raw.strip()
    if not t:
        return None
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _encode_image_b64(path: Path) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((512, 512), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _analyze_one(
    img_path: Path,
    folder: str,
    api_key: str,
    models: list[str],
) -> dict[str, Any]:
    rel_key = f"{folder}/{img_path.name}"
    b64 = _encode_image_b64(img_path)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = "No model succeeded"
    for model in models:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VLM_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 1500,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        for attempt in range(2):
            try:
                with httpx.Client(timeout=60.0) as client:
                    r = client.post("https://net.beaverai.org/v1/chat/completions", headers=headers, json=payload)
                if r.status_code in (429, 404, 502, 503):
                    last_err = f"{model}: HTTP {r.status_code}"
                    if attempt == 0 and r.status_code == 429:
                        time.sleep(2.0)
                        continue
                    break  # fall back to next model
                if r.status_code >= 400:
                    last_err = f"{model}: HTTP {r.status_code}: {r.text[:140]}"
                    break
                data = r.json()
                msg = ((data.get("choices") or [{}])[0].get("message") or {})
                raw_content = str(msg.get("content") or "").strip()
                parsed = _parse_json_obj(raw_content) or _parse_json_obj(str(msg.get("reasoning_content") or ""))
                if not parsed:
                    last_err = f"{model}: Invalid JSON"
                    break
                ranked = [str(c) for c in (parsed.get("visual_categories_ranked") or []) if str(c) in VISUAL_CATEGORIES]
                if not ranked:
                    ranked = ["Outros"]
                return {
                    "key": rel_key,
                    "folder": folder,
                    "path": str(img_path),
                    "ok": True,
                    "model_used": model,
                    "visual_categories_ranked": ranked[:4],
                    "top1_category": ranked[0],
                    "dataset_relevance": str(parsed.get("dataset_relevance") or "Incerto"),
                    "relevance_score": float(parsed.get("relevance_score") or 0.5),
                    "reason": str(parsed.get("reason") or "")[:300],
                }
            except Exception as exc:
                last_err = f"{model}: {str(exc)[:120]}"
                time.sleep(1.0)
    return {"key": rel_key, "folder": folder, "path": str(img_path), "ok": False, "error": last_err}


def run_vlm(limit: int, concurrency: int, models: list[str], per_category: int = 0) -> dict[str, Any]:
    api_key = _load_beaverai_key()
    all_imgs: list[tuple[str, Path]] = []
    for sub in sorted(DATASET_DIR.iterdir()):
        if sub.is_dir():
            sub_imgs = [
                (sub.name, p)
                for p in sorted(sub.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ]
            if per_category > 0:
                sub_imgs = sub_imgs[:per_category]
            all_imgs.extend(sub_imgs)
    if limit > 0:
        all_imgs = all_imgs[:limit]

    existing: dict[str, dict[str, Any]] = {}
    if OUT_VLM.exists():
        try:
            old = json.loads(OUT_VLM.read_text(encoding="utf-8"))
            for item in old.get("items") or []:
                if item.get("ok"):
                    existing[item["key"]] = item
        except Exception:
            pass

    pending = [(f, p) for (f, p) in all_imgs if f"{f}/{p.name}" not in existing]
    print(f"[VLM] Total={len(all_imgs)}, cached_ok={len(existing)}, pending={len(pending)}", flush=True)

    done_count = 0
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = {pool.submit(_analyze_one, p, f, api_key, models): f"{f}/{p.name}" for (f, p) in pending}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                existing[res["key"]] = res
                done_count += 1
                if done_count % 10 == 0 or done_count == len(pending):
                    OUT_VLM.parent.mkdir(parents=True, exist_ok=True)
                    OUT_VLM.write_text(
                        json.dumps({"models": models, "items": list(existing.values())}, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    ok_n = sum(1 for v in existing.values() if v.get("ok"))
                    print(f"[VLM] Progress {done_count}/{len(pending)} (total ok={ok_n})", flush=True)

    OUT_VLM.parent.mkdir(parents=True, exist_ok=True)
    payload = {"models": models, "items": list(existing.values())}
    OUT_VLM.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def run_clip_and_compare(vlm_payload: dict[str, Any]) -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoProcessor

    items = [it for it in (vlm_payload.get("items") or []) if it.get("ok") and Path(it["path"]).is_file()]
    if not items:
        raise RuntimeError("No valid VLM items to compare.")

    model_dir = ROOT / "workspace" / "models" / "embeddings" / "siglip2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir)).to(device).eval()

    cats = list(CLIP_PROMPTS.keys())
    texts = [CLIP_PROMPTS[c] for c in cats]
    with torch.inference_mode():
        t_in = processor(text=texts, padding="max_length", return_tensors="pt").to(device)
        t_feat = model.get_text_features(**t_in)
        if hasattr(t_feat, "pooler_output"):
            t_feat = t_feat.pooler_output
        t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)

    top1_agree = 0
    top3_agree = 0
    vlm_counts = Counter()
    clip_counts = Counter()
    rel_counts = Counter()
    doc_items = []
    comparisons = []

    batch_size = 32
    with torch.inference_mode():
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            imgs = [Image.open(it["path"]).convert("RGB") for it in batch]
            i_in = processor(images=imgs, return_tensors="pt").to(device)
            i_feat = model.get_image_features(**i_in)
            if hasattr(i_feat, "pooler_output"):
                i_feat = i_feat.pooler_output
            i_feat = i_feat / i_feat.norm(dim=-1, keepdim=True)
            sims = (i_feat @ t_feat.T).cpu().tolist()

            for it, row_sims in zip(batch, sims):
                ranked_clip = sorted(zip(cats, row_sims), key=lambda x: x[1], reverse=True)
                clip_top1 = ranked_clip[0][0]
                clip_top3 = [c for c, _ in ranked_clip[:3]]
                vlm_top1 = it["top1_category"]
                vlm_ranked = it["visual_categories_ranked"]

                vlm_counts[vlm_top1] += 1
                clip_counts[clip_top1] += 1
                rel_counts[it["dataset_relevance"]] += 1

                agree1 = (vlm_top1 == clip_top1)
                agree3 = bool(set(vlm_ranked[:3]) & set(clip_top3))
                if agree1:
                    top1_agree += 1
                if agree3:
                    top3_agree += 1
                if vlm_top1 == "Documento" or "Documento" in vlm_ranked[:2]:
                    doc_items.append({"key": it["key"], "vlm": vlm_ranked, "clip": clip_top3, "reason": it["reason"]})

                comparisons.append({
                    "key": it["key"],
                    "folder": it["folder"],
                    "vlm_top1": vlm_top1,
                    "vlm_ranked": vlm_ranked,
                    "vlm_relevance": it["dataset_relevance"],
                    "clip_top1": clip_top1,
                    "clip_top3": clip_top3,
                    "agree_top1": agree1,
                    "agree_top3": agree3,
                })

    n = len(comparisons)
    report = {
        "total_compared": n,
        "top1_agreement": top1_agree,
        "top1_agreement_pct": round(100.0 * top1_agree / max(1, n), 2),
        "top3_overlap": top3_agree,
        "top3_overlap_pct": round(100.0 * top3_agree / max(1, n), 2),
        "vlm_category_counts": dict(vlm_counts),
        "clip_category_counts": dict(clip_counts),
        "dataset_relevance_counts": dict(rel_counts),
        "documento_items_count": len(doc_items),
        "documento_samples": doc_items[:20],
        "items": comparisons,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="Max images (0 = all)")
    ap.add_argument("--per-category", type=int, default=0, help="Balanced sample per category folder")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--models", nargs="*", default=DEFAULT_FALLBACK_MODELS)
    ap.add_argument("--clip-only", action="store_true")
    args = ap.parse_args()

    if args.clip_only and OUT_VLM.exists():
        vlm_payload = json.loads(OUT_VLM.read_text(encoding="utf-8"))
    else:
        vlm_payload = run_vlm(args.limit, args.concurrency, args.models, per_category=args.per_category)

    rep = run_clip_and_compare(vlm_payload)
    print(json.dumps({k: v for k, v in rep.items() if k != "items"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
