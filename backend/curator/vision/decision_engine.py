"""Phase 3: 5-Axis Multimodal Decision Engine, Conditional DAG Router, Calibration & Abstention.

Axes produced for every versioned `(asset_id, asset_sha256)`:
  - Axis 1 (`container_type`): `direct_canvas | ui_screenshot | physical_capture | composite_layout`
  - Axis 2 (`content_types`, multilabel [0, 1]): `illustration, photography, 3d_render, comic_panel,
            chart_infographic, document_page, meme, ui_only, other`
  - Axis 3 (`technique`, multilabel [0, 1]): `digital_2d, line_art_sketch, cel_shading,
            traditional_scan, cgi_3d, photorealistic, pixel_art, collage_photomontage`
  - Axis 4 (`elements`): spatial ratios & bboxes (`text_area_ratio`, `ui_chrome_ratio`,
            `watermark_area_ratio`, `irl_object_area_ratio`, `smart_crop_candidate`)
  - Axis 5 (`relevance`): profile-derived decision (`relevant | recoverable_by_crop |
            potentially_relevant | not_relevant | uncertain`) with 4 formal abstention triggers.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import cv2

from ..config import Settings
from ..db import Database, jdump, jload, now_iso
from ..model_runner import VisionModelRunner
from ..workspace import Workspace
from .region_analyzer import RegionAnalyzer, detect_ui_chrome_and_inner_frame
from .vram_pool import ResidentVisionPool

PIPELINE_VERSION = "multimodal-dag-v1"

CONTENT_TO_PT_CATEGORY = {
    "illustration": "Ilustração",
    "photography": "Fotografia",
    "3d_render": "Renderização 3D",
    "comic_panel": "Quadrinho",
    "chart_infographic": "Gráfico",
    "document_page": "Documento",
    "meme": "Meme",
    "ui_only": "Screenshot",
    "other": "Outros",
}

DECISION_TO_PT_RELEVANCE = {
    "relevant": "Relevante",
    "recoverable_by_crop": "Potencialmente relevante",
    "potentially_relevant": "Potencialmente relevante",
    "not_relevant": "Não relevante",
    "uncertain": "Incerto",
}

PROFILE_CONTENT_RULES: dict[str, dict[str, set[str]]] = {
    "illustration_2d": {
        "relevant": {"illustration", "comic_panel"},
        "potentially_relevant": {"3d_render"},
        "not_relevant": {"photography", "chart_infographic", "document_page", "meme", "ui_only"},
    },
    "photography_irl": {
        "relevant": {"photography"},
        "potentially_relevant": set(),
        "not_relevant": {"illustration", "comic_panel", "3d_render", "chart_infographic", "document_page", "meme", "ui_only"},
    },
    "mixed_multimodal": {
        "relevant": {"illustration", "photography", "3d_render", "comic_panel"},
        "potentially_relevant": {"document_page", "chart_infographic"},
        "not_relevant": {"meme", "ui_only"},
    },
}

VLM_ARBITRATION_PROMPT = (
    "Analise a imagem em 4 eixos independentes (não force classe única se for híbrida). "
    "Responda APENAS um JSON válido com o formato exato:\n"
    "{\n"
    '  "container_type": "direct_canvas | ui_screenshot | physical_capture | composite_layout",\n'
    '  "content_types": {"illustration": 0.0, "photography": 0.0, "3d_render": 0.0, "comic_panel": 0.0, '
    '"chart_infographic": 0.0, "document_page": 0.0, "meme": 0.0, "ui_only": 0.0},\n'
    '  "techniques": ["digital_2d | line_art_sketch | cgi_3d | photorealistic | collage_photomontage"],\n'
    '  "notes": "justificativa curta"\n'
    "}"
)


def _clamp01(v: float) -> float:
    return max(0.0001, min(0.9999, float(v)))


def calibrate_prob(prob: float, temp: float = 1.0, bias: float = 0.0) -> float:
    """Apply post-hoc Temperature Scaling in logit space."""
    p = _clamp01(prob)
    logit = math.log(p / (1.0 - p))
    t = max(0.15, float(temp))
    scaled = (logit - float(bias)) / t
    return round(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, scaled)))), 4)


def parse_hydra_signals(tag_str: str) -> dict[str, bool]:
    tags = {t.strip().lower() for t in tag_str.split(",") if t.strip()}
    return {
        "has_3d": bool(tags & {"3d (artwork)", "3d", "cgi", "blender (medium)", "vrchat", "source filmmaker"}),
        "has_photo": bool(tags & {"photo", "photography (artwork)", "real", "irl"}),
        "has_sketch": bool(tags & {"sketch", "line art", "monochrome", " doodle", "rough sketch"}),
        "has_cel": bool(tags & {"cel shading", "anime", "flat colors"}),
        "has_pixel": bool(tags & {"pixel art", "low res"}),
        "has_traditional": bool(tags & {"traditional media (artwork)", "watercolor (medium)", "pencil (medium)"}),
        "has_comic": bool(tags & {"comic", "speech bubble", "dialogue", "4koma", "multiple panels"}),
        "has_text": bool(tags & {"text", "english text", "japanese text", "dialogue", "speech bubble"}),
        "has_refsheet": bool(tags & {"reference sheet", "character sheet", "turnaround", "multiple views", "model sheet"}),
        "has_character": bool(tags & {"solo", "anthro", "humanoid", "human", "mammal", "female", "male", "1girl", "1boy"}),
        "has_electronics_irl": bool(tags & {"computer", "laptop", "electronics", "smartphone", "cellphone"}),
    }


class MultimodalDecisionService:
    def __init__(
        self,
        *,
        ws: Workspace,
        db: Database,
        runner: VisionModelRunner,
        settings: Settings | None = None,
        region_analyzer: RegionAnalyzer | None = None,
        vram_pool: ResidentVisionPool | None = None,
    ):
        self.ws = ws
        self.db = db
        self.runner = runner
        self.settings = settings
        self.vram_pool = vram_pool or ResidentVisionPool(ws)
        self.regions = region_analyzer or RegionAnalyzer(ws, runner)
        self.cal_file = ws.p("state", "temperature_scaling.json")

    def _profile_cfg(self, profile: str) -> dict[str, Any]:
        defaults = {
            "target_resolution": 768,
            "min_crop_px": 0,
            "upscale_mode": "none",
            "min_resolution_px": 0,
            "min_quality_score": 0.0,
            "tau_low": 0.38,
            "tau_high": 0.68,
            "ood_min_activation": 0.28,
            "max_interior_text_ratio": 0.12,
            "allow_meme_with_illustration": True,
        }
        if not self.settings:
            return defaults
        prof_cfg = self.settings.get(f"curation.profiles.{profile}", {}) or {}
        return {**defaults, **prof_cfg}

    def _load_calibration(self) -> dict[str, dict[str, float]]:
        if self.cal_file.is_file():
            return jload(self.cal_file.read_text(encoding="utf-8"), {})
        return {}

    def _cal(self, cls_name: str, raw_p: float, cal_map: dict[str, dict[str, float]]) -> float:
        cfg = cal_map.get(cls_name) or {}
        return calibrate_prob(raw_p, temp=cfg.get("T", 1.0), bias=cfg.get("b", 0.0))

    def _record_evidence(
        self,
        asset_id: int | None,
        asset_sha256: str,
        model_id: str,
        scores: dict[str, Any],
        latency_ms: float,
    ) -> None:
        if asset_id is None:
            return
        self.db.execute(
            """
            INSERT INTO vision_run_evidence(asset_id, asset_sha256, model_id, model_version, latency_ms, raw_scores_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (int(asset_id), asset_sha256, model_id, PIPELINE_VERSION, round(latency_ms, 1), jdump(scores), now_iso()),
        )

    def classify_asset(
        self,
        *,
        asset_id: int | None = None,
        path: str | None = None,
        dataset_profile: str = "illustration_2d",
        target_resolution: int | None = None,
        min_crop_px: int | None = None,
        upscale_mode: str | None = None,
        min_resolution_px: int | None = None,
        min_quality_score: float | None = None,
        tau_low: float | None = None,
        tau_high: float | None = None,
        enable_hydra: bool = True,
        enable_spatial_routing: bool = True,
        enable_smart_crop: bool = True,
        enable_vlm_arbitration: bool = False,
        use_resident_pool: bool = True,
        device: str = "auto",
    ) -> dict[str, Any]:
        """Execute the conditional multimodal DAG for a single asset or file path."""
        import hashlib

        pcfg = self._profile_cfg(dataset_profile)
        eff_target_res = int(pcfg["target_resolution"] if target_resolution is None else target_resolution)
        eff_min_crop = int(pcfg["min_crop_px"] if min_crop_px is None else min_crop_px)
        eff_upscale = str(pcfg["upscale_mode"] if upscale_mode is None else upscale_mode)
        eff_min_res = int(pcfg["min_resolution_px"] if min_resolution_px is None else min_resolution_px)
        eff_min_qual = float(pcfg["min_quality_score"] if min_quality_score is None else min_quality_score)
        eff_tau_low = float(pcfg["tau_low"] if tau_low is None else tau_low)
        eff_tau_high = float(pcfg["tau_high"] if tau_high is None else tau_high)
        eff_ood_min = float(pcfg.get("ood_min_activation", 0.28))
        eff_max_text = float(pcfg.get("max_interior_text_ratio", 0.12))
        allow_meme_art = bool(pcfg.get("allow_meme_with_illustration", True))

        if asset_id is not None:
            row = self.db.one("SELECT * FROM assets WHERE id=?", (int(asset_id),))
            if not row:
                raise FileNotFoundError(f"Asset {asset_id} not found")
            img_path = Path(str(row["path"]))
            asset_sha = str(row["sha256"])
        elif path:
            img_path = self.runner.resolve_target_path(path=path)
            asset_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        else:
            raise ValueError("Provide either asset_id or path.")

        if not img_path.is_file():
            raise FileNotFoundError(f"Image file missing on disk: {img_path}")

        cal_map = self._load_calibration()
        evidence_trail: list[dict[str, Any]] = []
        unresolved_divergences: list[dict[str, Any]] = []

        # ---- Stage 0: Cheap Geometry & UI Bar Inspection (< 5 ms) -----------
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Failed to decode image: {img_path}")
        ui_geom = detect_ui_chrome_and_inner_frame(img_bgr)

        # ---- Stage 1: Core Visual Models (SigLIP+DINOv2 + Hydra signals) ----
        t0 = time.perf_counter()
        if use_resident_pool:
            dom = self.vram_pool.infer_domain_classifier(img_path, device=device)
            dom_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        else:
            d_inv = self.runner.invoke("domain-classifier", path=str(img_path), device=device)
            dom_ms = float(d_inv.get("latency_ms") or 0.0)
            ranked = ((d_inv.get("results") or [{}])[0].get("ranked_categories") or [])
            dom = {
                "scores": {r["category"]: float(r["prob"]) for r in ranked},
                "ranked_categories": ranked,
                "per_model": {},
            }
        sc = dom["scores"]
        self._record_evidence(asset_id, asset_sha, "domain-classifier", sc, dom_ms)
        evidence_trail.append({"model": "domain-classifier", "latency_ms": dom_ms, "top": dom["ranked_categories"][:3]})

        # Read existing .txt sidecar tags if already generated by Hydra 3.5, or invoke Hydra when enabled
        hydra_tags_str = ""
        txt_sidecar = img_path.with_suffix(".txt")
        if txt_sidecar.is_file():
            hydra_tags_str = txt_sidecar.read_text(encoding="utf-8", errors="replace").strip()
            evidence_trail.append({"model": "hydra-3.5-sidecar", "latency_ms": 0.1, "tags_preview": hydra_tags_str[:120]})
        elif enable_hydra:
            h_inv = self.runner.invoke("redrocket-hydra-3.5", path=str(img_path), device=device)
            if h_inv.get("ok") and isinstance(h_inv.get("results"), list) and h_inv["results"]:
                hydra_tags_str = str(h_inv["results"][0].get("tags") or "")
                self._record_evidence(asset_id, asset_sha, "redrocket-hydra-3.5", {"tags": hydra_tags_str[:400]}, float(h_inv.get("latency_ms") or 0.0))
                evidence_trail.append({"model": "redrocket-hydra-3.5", "latency_ms": h_inv.get("latency_ms"), "tags_preview": hydra_tags_str[:120]})

        hsig = parse_hydra_signals(hydra_tags_str)

        # Map Stage 1 raw evidence into 4-axis prior scores
        p_art_raw = max(float(sc.get("Realartworks", 0.0)), 0.75 * float(sc.get("stylized_ai_or_misc_art", 0.0)))
        p_photo_raw = max(
            float(sc.get("photos_people_irl", 0.0)),
            float(sc.get("photos_animals", 0.0)),
            float(sc.get("randomobjects", 0.0)),
            float(sc.get("products_books_packaging", 0.0)),
        )
        p_screen_raw = float(sc.get("screenshots_ui", 0.0))
        p_meme_raw = float(sc.get("memes_comics_shitpost", 0.0))
        p_chart_raw = float(sc.get("charts_infographics_text", 0.0))
        p_pack_raw = float(sc.get("products_books_packaging", 0.0))

        content_scores = {
            "illustration": self._cal("illustration", min(0.99, p_art_raw + (0.12 if hsig["has_character"] and not hsig["has_photo"] else 0.0)), cal_map),
            "photography": self._cal("photography", min(0.99, p_photo_raw + (0.20 if hsig["has_photo"] else 0.0)), cal_map),
            "3d_render": self._cal("3d_render", 0.82 if hsig["has_3d"] else (0.25 * float(sc.get("stylized_ai_or_misc_art", 0.0))), cal_map),
            "comic_panel": self._cal("comic_panel", 0.84 if hsig["has_comic"] else (0.35 * p_meme_raw if hsig["has_text"] else 0.05), cal_map),
            "chart_infographic": self._cal("chart_infographic", p_chart_raw, cal_map),
            "document_page": self._cal("document_page", 0.65 * p_chart_raw, cal_map),
            "meme": self._cal("meme", p_meme_raw if not hsig["has_comic"] else 0.45 * p_meme_raw, cal_map),
            "ui_only": self._cal("ui_only", p_screen_raw * (1.0 - 0.6 * p_art_raw), cal_map),
            "other": round(float(sc.get("extras", 0.02)), 4),
        }

        # Check SigLIP vs DINOv2 internal disagreement if both backbones ran
        pm = dom.get("per_model") or {}
        if "siglip384" in pm and "dinov2_large" in pm:
            diff_art = abs(float(pm["siglip384"].get("Realartworks", 0.0)) - float(pm["dinov2_large"].get("Realartworks", 0.0)))
            if diff_art > 0.45:
                unresolved_divergences.append({
                    "pair": "siglip384_vs_dinov2_large",
                    "attribute": "illustration",
                    "delta": round(diff_art, 4),
                })

        # ---- Stage 2: Uncertainty & Spatial Trigger Evaluation --------------
        needs_spatial = enable_spatial_routing and (
            ui_geom["has_ui_bars"]
            or ui_geom["is_mobile_aspect"]
            or p_screen_raw >= 0.18
            or p_chart_raw >= 0.18
            or p_meme_raw >= 0.20
            or p_pack_raw >= 0.25
            or hsig["has_text"]
            or bool(unresolved_divergences)
        )

        spatial: dict[str, Any] = {
            "width": int(img_bgr.shape[1]),
            "height": int(img_bgr.shape[0]),
            "text_area_ratio": 0.0,
            "interior_text_ratio": 0.0,
            "text_box_count": 0,
            "ui_chrome_ratio": ui_geom["ui_chrome_ratio"],
            "is_mobile_aspect": ui_geom["is_mobile_aspect"],
            "watermark_area_ratio": 0.0,
            "irl_object_area_ratio": 0.0,
            "has_text_overlay": hsig["has_text"],
            "has_watermark": False,
            "has_ui_frame": ui_geom["has_ui_bars"] or ui_geom["is_mobile_aspect"],
            "has_irl_object": hsig["has_electronics_irl"],
            "candidate_crop_xyxy": ui_geom["inner_frame_xyxy"],
            "ocr_boxes": [],
            "yolo_boxes": [],
            "watermark_boxes": [],
        }

        if needs_spatial:
            t_sp = time.perf_counter()
            spatial = self.regions.analyze_regions(
                img_path,
                run_ocr=True,
                run_yolo=(p_photo_raw >= 0.20 or p_pack_raw >= 0.20 or hsig["has_electronics_irl"]),
                run_watermark=False,
                device=device,
            )
            sp_ms = round((time.perf_counter() - t_sp) * 1000.0, 1)
            self._record_evidence(
                asset_id,
                asset_sha,
                "region-analyzer",
                {
                    "text_area_ratio": spatial["text_area_ratio"],
                    "ui_chrome_ratio": spatial["ui_chrome_ratio"],
                    "text_box_count": spatial["text_box_count"],
                },
                sp_ms,
            )
            evidence_trail.append({
                "model": "region-analyzer(rapidocr+ui+yolo)",
                "latency_ms": sp_ms,
                "text_boxes": spatial["text_box_count"],
                "text_area_ratio": spatial["text_area_ratio"],
                "ui_chrome_ratio": spatial["ui_chrome_ratio"],
            })

            # Refine Document vs Reference Sheet using spatial text density + Hydra character signal
            if spatial["text_area_ratio"] >= 0.14 and content_scores["illustration"] < 0.45:
                content_scores["document_page"] = max(content_scores["document_page"], min(0.95, 0.55 + spatial["text_area_ratio"]))
            elif hsig["has_character"] and spatial["text_area_ratio"] < 0.12 and content_scores["illustration"] >= 0.65:
                # Reference sheet / annotated character sketch: suppress false document top-1
                content_scores["document_page"] = min(content_scores["document_page"], 0.22)

        # Determine Axis A1 Container Type
        if p_screen_raw >= 0.45 or spatial["ui_chrome_ratio"] >= 0.10 or (spatial["is_mobile_aspect"] and spatial["text_box_count"] >= 2):
            container_type = "ui_screenshot"
            container_conf = round(max(p_screen_raw, min(0.97, 0.60 + spatial["ui_chrome_ratio"] * 2.0)), 4)
        elif p_pack_raw >= 0.50 or (content_scores["photography"] >= 0.55 and (content_scores["illustration"] >= 0.35 or spatial["has_irl_object"])):
            container_type = "physical_capture"
            container_conf = round(max(p_pack_raw, content_scores["photography"]), 4)
        elif content_scores["meme"] >= 0.60 or (hsig["has_photo"] and hsig["has_character"] and p_meme_raw >= 0.40):
            container_type = "composite_layout"
            container_conf = round(max(content_scores["meme"], p_meme_raw), 4)
        else:
            container_type = "direct_canvas"
            container_conf = round(max(0.65, 1.0 - max(p_screen_raw, spatial["ui_chrome_ratio"])), 4)

        # ---- Stage 3B: Non-Destructive Smart Crop Proposal ------------------
        smart_crop: dict[str, Any] | None = None
        if (
            enable_smart_crop
            and container_type in ("ui_screenshot", "physical_capture", "composite_layout")
            and (content_scores["illustration"] >= 0.35 or content_scores["comic_panel"] >= 0.35)
        ):
            def _rescore_crop(crop_path: Path) -> dict[str, float]:
                sub_bgr = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
                sub_ui = detect_ui_chrome_and_inner_frame(sub_bgr) if sub_bgr is not None else {"ui_chrome_ratio": 0.0}
                if use_resident_pool:
                    sub_dom = self.vram_pool.infer_domain_classifier(crop_path, device=device)["scores"]
                else:
                    sinv = self.runner.invoke("domain-classifier", path=str(crop_path), device=device)
                    s_rk = ((sinv.get("results") or [{}])[0].get("ranked_categories") or [])
                    sub_dom = {r["category"]: float(r["prob"]) for r in s_rk}
                return {
                    "illustration": round(max(float(sub_dom.get("Realartworks", 0.0)), float(sub_dom.get("stylized_ai_or_misc_art", 0.0))), 4),
                    "ui_screenshot": round(max(float(sub_dom.get("screenshots_ui", 0.0)), float(sub_ui["ui_chrome_ratio"])), 4),
                }

            smart_crop = self.regions.propose_smart_crop(
                img_path,
                spatial=spatial,
                target_resolution=eff_target_res,
                min_crop_px=eff_min_crop,
                upscale_mode=eff_upscale,
                max_interior_text_ratio=eff_max_text,
                re_score_fn=_rescore_crop,
                device=device,
            )
            evidence_trail.append({
                "model": "smart-crop-proposer",
                "eligible": smart_crop["eligible"],
                "crop_xyxy": smart_crop["crop_xyxy"],
                "target_resolution": eff_target_res,
                "upscale_mode": eff_upscale,
                "reasons_failed": smart_crop["reasons_failed"],
            })

        # ---- Stage 3C: Optional VLM Arbitration on Residual Ambiguity -------
        sorted_contents = sorted(content_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_c, top_p = sorted_contents[0]
        is_ambiguous = (eff_tau_low <= top_p <= eff_tau_high) or bool(unresolved_divergences)

        if enable_vlm_arbitration and is_ambiguous:
            try:
                vres = self.runner.infer_vlm_provider(
                    provider_id=None,  # Prefers LM Studio local/LAN first, then BeaverAI fallback
                    prompt=VLM_ARBITRATION_PROMPT,
                    path=str(img_path),
                    max_tokens=700,
                )
                if vres.get("ok") and vres.get("response"):
                    m_json = re.search(r"\{.*\}", str(vres["response"]), flags=re.DOTALL)
                    if m_json:
                        vobj = json.loads(m_json.group(0))
                        if vobj.get("container_type") in ("direct_canvas", "ui_screenshot", "physical_capture", "composite_layout"):
                            container_type = str(vobj["container_type"])
                        for ck, cv in (vobj.get("content_types") or {}).items():
                            if ck in content_scores:
                                content_scores[ck] = round(0.55 * content_scores[ck] + 0.45 * float(cv), 4)
                        unresolved_divergences.clear()
                        self._record_evidence(asset_id, asset_sha, f"vlm:{vres.get('provider_name')}", vobj, float(vres.get("latency_ms") or 0.0))
                        evidence_trail.append({"model": f"vlm:{vres.get('model')}", "latency_ms": vres.get("latency_ms")})
            except Exception as exc:
                evidence_trail.append({"model": "vlm-arbitrator", "error": str(exc)[:160]})

        # Axis B: Technique scores
        technique_scores = {
            "digital_2d": round(content_scores["illustration"] * (0.45 if hsig["has_traditional"] else 0.95), 4),
            "line_art_sketch": 0.88 if hsig["has_sketch"] else 0.08,
            "cel_shading": 0.82 if hsig["has_cel"] else 0.15,
            "traditional_scan": 0.85 if hsig["has_traditional"] else 0.05,
            "cgi_3d": content_scores["3d_render"],
            "photorealistic": content_scores["photography"],
            "pixel_art": 0.88 if hsig["has_pixel"] else 0.02,
            "collage_photomontage": 0.82 if container_type == "composite_layout" else 0.08,
        }
        active_techniques = {k: v for k, v in technique_scores.items() if v >= 0.30} or {"digital_2d": technique_scores["digital_2d"]}

        # ---- Stage 4: Profile Policy & 4 Formal Abstention Triggers ---------
        sorted_contents = sorted(content_scores.items(), key=lambda kv: kv[1], reverse=True)
        primary_content, primary_score = sorted_contents[0]
        prof_rules = PROFILE_CONTENT_RULES.get(dataset_profile, PROFILE_CONTENT_RULES["illustration_2d"])

        abstention = False
        review_reason: str | None = None
        review_kind: str | None = None

        img_h, img_w = img_bgr.shape[:2]
        small_cfg = (self.settings.get("curation.small_artifact_filter", {}) if self.settings else {}) or {}
        small_enabled = bool(small_cfg.get("enabled", False))
        min_dim_thr = int(small_cfg.get("min_dimension_px", 128))
        min_area_thr = int(small_cfg.get("min_area_px", 16384))
        exempt_rel = bool(small_cfg.get("exempt_relevant", True))
        is_tiny_artifact = small_enabled and (min(img_w, img_h) < min_dim_thr or (img_w * img_h) < min_area_thr)

        rel_max = max((content_scores[c] for c in prof_rules["relevant"] if c in content_scores), default=0.0)
        pot_max = max((content_scores[c] for c in prof_rules["potentially_relevant"] if c in content_scores), default=0.0)

        # Trigger 1: OOD low activation across all known content classes
        if primary_score < eff_ood_min:
            decision = "uncertain"
            abstention = True
            review_reason = f"ood_low_activation (max={primary_score})"
            review_kind = "abstention"
        # Trigger 2: Pending Smart Crop approval on hybrid container (including memes with artwork)
        elif smart_crop and smart_crop.get("eligible"):
            decision = "recoverable_by_crop"
            abstention = False
            review_reason = "smart_crop_candidate_ready"
            review_kind = "smart_crop_approval"
        # Trigger 3: Unresolved inter-specialist conflict
        elif unresolved_divergences:
            decision = "uncertain"
            abstention = True
            review_reason = f"unresolved_specialist_conflict ({unresolved_divergences[0]['pair']})"
            review_kind = "model_conflict"
        # Small-artifact optional filter (never silently drops important relevant content)
        elif is_tiny_artifact:
            if exempt_rel and rel_max >= eff_tau_low:
                decision = "uncertain"
                abstention = True
                review_reason = f"small_artifact_with_relevant_signal ({img_w}x{img_h}, rel={rel_max})"
                review_kind = "abstention"
            else:
                decision = "not_relevant"
                review_reason = f"small_artifact_filtered ({img_w}x{img_h})"
        # User-configured minimum resolution gate (0 = disabled by default)
        elif eff_min_res > 0 and min(img_w, img_h) < eff_min_res:
            decision = "uncertain" if (exempt_rel and rel_max >= eff_tau_high) else "not_relevant"
            abstention = decision == "uncertain"
            review_reason = f"below_configured_min_resolution ({img_w}x{img_h} < {eff_min_res})"
            review_kind = "abstention" if abstention else None
        # Meme-specific handling: memes often mix screenshots, collages, text & artwork;
        # never auto-discard as useless when relevant illustration/comic signal coexists.
        elif content_scores["meme"] >= 0.45 and allow_meme_art and rel_max >= 0.40:
            decision = "potentially_relevant"
            review_reason = "meme_with_embedded_artwork_preserved"
        else:
            # Trigger 4: Calibrated selective margin band [tau_low, tau_high]
            if eff_tau_low <= rel_max <= eff_tau_high:
                decision = "uncertain"
                abstention = True
                review_reason = f"selective_margin_band (rel_score={rel_max} in [{eff_tau_low}, {eff_tau_high}])"
                review_kind = "abstention"
            elif rel_max > eff_tau_high:
                if container_type in ("ui_screenshot", "physical_capture") and dataset_profile == "illustration_2d":
                    decision = "uncertain"
                    abstention = True
                    review_reason = f"contaminated_container_{container_type}_crop_ineligible"
                    review_kind = "abstention"
                else:
                    decision = "relevant"
            elif pot_max >= eff_tau_low:
                decision = "potentially_relevant"
            else:
                decision = "not_relevant"

        # Optional user-configured quality score threshold (0.0 = disabled)
        if eff_min_qual > 0.0 and decision == "relevant":
            qres = self.runner.invoke("aesthetic-quality", path=str(img_path), device=device)
            if qres.get("ok") and isinstance(qres.get("results"), list) and qres["results"]:
                aes_score = float(qres["results"][0].get("aesthetic", 1.0))
                if aes_score < eff_min_qual:
                    decision = "uncertain"
                    abstention = True
                    review_reason = f"below_min_quality_score ({aes_score:.3f} < {eff_min_qual})"
                    review_kind = "abstention"

        axes_payload = {
            "container": {"label": container_type, "calibrated_conf": container_conf},
            "content": content_scores,
            "active_contents": [k for k, v in sorted_contents if v >= 0.35] or [primary_content],
            "technique": active_techniques,
            "elements": {
                "text_area_ratio": spatial["text_area_ratio"],
                "interior_text_ratio": spatial["interior_text_ratio"],
                "text_box_count": spatial["text_box_count"],
                "ui_chrome_ratio": spatial["ui_chrome_ratio"],
                "watermark_area_ratio": spatial["watermark_area_ratio"],
                "irl_object_area_ratio": spatial["irl_object_area_ratio"],
                "has_ui_frame": spatial["has_ui_frame"],
                "has_text_overlay": spatial["has_text_overlay"],
                "smart_crop_candidate": smart_crop["crop_xyxy"] if (smart_crop and smart_crop.get("eligible")) else None,
            },
            "relevance": {
                "profile": dataset_profile,
                "decision": decision,
                "abstention": abstention,
                "review_reason": review_reason,
            },
        }

        # Persist versioned decision, region annotations, review_queue, and legacy 2-axis sync
        if asset_id is not None:
            now = now_iso()
            aid = int(asset_id)
            self.db.execute("UPDATE multimodal_decisions SET is_current=0 WHERE asset_id=?", (aid,))
            self.db.execute(
                """
                INSERT INTO multimodal_decisions(
                    asset_id, asset_sha256, pipeline_version, dataset_profile,
                    container_type, primary_content, decision, abstention, review_reason,
                    axes_json, evidence_trail_json, unresolved_divergences_json, is_current, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    aid,
                    asset_sha,
                    PIPELINE_VERSION,
                    dataset_profile,
                    container_type,
                    primary_content,
                    decision,
                    1 if abstention else 0,
                    review_reason,
                    jdump(axes_payload),
                    jdump(evidence_trail),
                    jdump(unresolved_divergences),
                    now,
                ),
            )

            if smart_crop and smart_crop.get("eligible"):
                self.db.execute(
                    """
                    INSERT INTO region_annotations(asset_id, asset_sha256, kind, bbox_or_poly_json, score, meta_json, source_model, created_at)
                    VALUES (?, ?, 'smart_crop_proposal', ?, ?, ?, 'region_analyzer', ?)
                    """,
                    (aid, asset_sha, jdump(smart_crop["crop_xyxy"]), smart_crop["area_ratio"], jdump(smart_crop), now),
                )

            if review_kind and review_reason:
                # Supersede older pending queue items of same kind for this asset
                self.db.execute(
                    "UPDATE review_queue SET status='superseded', updated_at=? WHERE asset_id=? AND kind=? AND status='pending'",
                    (now, aid, review_kind),
                )
                self.db.execute(
                    """
                    INSERT INTO review_queue(asset_id, asset_sha256, kind, status, priority, reason, proposal_json, created_at, updated_at)
                    VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?)
                    """,
                    (
                        aid,
                        asset_sha,
                        review_kind,
                        90 if review_kind == "smart_crop_approval" else 60,
                        review_reason,
                        jdump({"smart_crop": smart_crop, "axes": axes_payload}),
                        now,
                        now,
                    ),
                )

            # Backward-compatible 2-axis summary for Dashboard coverage analytics
            pt_cat = "Screenshot" if (container_type == "ui_screenshot" and primary_content == "ui_only") else CONTENT_TO_PT_CATEGORY.get(primary_content, "Outros")
            pt_rel = DECISION_TO_PT_RELEVANCE.get(decision, "Incerto")
            self.db.execute(
                """
                INSERT INTO asset_classifications(asset_id, visual_category, dataset_relevance, confidence, source, reason, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(asset_id) DO UPDATE SET
                  visual_category=excluded.visual_category,
                  dataset_relevance=excluded.dataset_relevance,
                  confidence=excluded.confidence,
                  source=excluded.source,
                  reason=excluded.reason,
                  updated_at=excluded.updated_at
                """,
                (aid, pt_cat, pt_rel, primary_score, PIPELINE_VERSION, review_reason or container_type, now),
            )

        return {
            "ok": True,
            "asset_id": asset_id,
            "asset_sha256": asset_sha,
            "path": str(img_path),
            "pipeline_version": PIPELINE_VERSION,
            "axes": axes_payload,
            "smart_crop_proposal": smart_crop,
            "evidence_trail": evidence_trail,
            "unresolved_divergences": unresolved_divergences,
        }
