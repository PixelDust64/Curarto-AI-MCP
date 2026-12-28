"""Two-axis dataset classification:
  Axis A — Visual Category (what the image IS, reusable across any project)
  Axis B — Dataset Relevance (what it is WORTH for the current training profile)
"""
from __future__ import annotations

from typing import Any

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

DATASET_RELEVANCES = [
    "Relevante",
    "Potencialmente relevante",
    "Não relevante",
    "Incerto",
]

# Configurable dataset profiles mapping Axis A -> Axis B
DATASET_PROFILES: dict[str, dict[str, str]] = {
    "illustration_2d": {
        "Ilustração": "Relevante",
        "Quadrinho": "Relevante",
        "Renderização 3D": "Potencialmente relevante",
        "Fotografia": "Não relevante",
        "Screenshot": "Não relevante",
        "Meme": "Não relevante",
        "Gráfico": "Não relevante",
        "Documento": "Não relevante",
        "Outros": "Incerto",
    },
    "photography_irl": {
        "Fotografia": "Relevante",
        "Ilustração": "Não relevante",
        "Quadrinho": "Não relevante",
        "Renderização 3D": "Não relevante",
        "Screenshot": "Não relevante",
        "Meme": "Não relevante",
        "Gráfico": "Não relevante",
        "Documento": "Não relevante",
        "Outros": "Incerto",
    },
    "mixed_multimodal": {
        "Ilustração": "Relevante",
        "Fotografia": "Relevante",
        "Renderização 3D": "Relevante",
        "Quadrinho": "Relevante",
        "Screenshot": "Potencialmente relevante",
        "Meme": "Não relevante",
        "Gráfico": "Não relevante",
        "Documento": "Não relevante",
        "Outros": "Incerto",
    },
}

# Maps legacy Pre-Fly / VLM category folder names to Axis A
LEGACY_TO_VISUAL_CATEGORY: dict[str, str] = {
    "Realartworks": "Ilustração",
    "stylized_ai_or_misc_art": "Ilustração",
    "photos_people_irl": "Fotografia",
    "photos_animals": "Fotografia",
    "products_books_packaging": "Fotografia",
    "randomobjects": "Fotografia",
    "screenshots_ui": "Screenshot",
    "memes_comics_shitpost": "Meme",
    "charts_infographics_text": "Gráfico",
    "extras": "Outros",
}


def map_axes(
    raw_category: str,
    *,
    confidence: float = 1.0,
    profile: str = "illustration_2d",
    uncertain_below: float = 0.55,
) -> dict[str, Any]:
    """Map a raw/Pre-Fly category + confidence into Axis A and Axis B."""
    vis = LEGACY_TO_VISUAL_CATEGORY.get(raw_category, raw_category)
    if vis not in VISUAL_CATEGORIES:
        vis = "Outros"

    prof_map = DATASET_PROFILES.get(profile, DATASET_PROFILES["illustration_2d"])
    if confidence < uncertain_below:
        rel = "Incerto"
    else:
        rel = prof_map.get(vis, "Incerto")

    return {
        "visual_category": vis,
        "dataset_relevance": rel,
        "confidence": round(float(confidence), 4),
    }
