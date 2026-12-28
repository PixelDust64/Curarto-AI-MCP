"""3-Level Perceptual & Structural Deduplication.

Level 1: Perceptual hash (pHash via `imagehash`) for near-identical recompressions/resizes.
Level 2: Visual embeddings (`SigLIP2` / `OpenCLIP` + `FAISS`) as CANDIDATE RETRIEVAL ONLY
         (never deletes by embedding similarity alone).
Level 3: Local structural verification (resized grayscale SSIM) to confirm whether a
         retrieved candidate is truly the same artwork vs. a visually similar distinct work.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def compute_phash(path: Path, hash_size: int = 8) -> str:
    import imagehash

    with Image.open(path) as im:
        return str(imagehash.phash(im.convert("RGB"), hash_size=hash_size))


def phash_distance(h1: str, h2: str) -> int:
    import imagehash

    return int(imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2))


def compute_ssim(path_a: Path, path_b: Path, size: int = 256) -> float:
    """Fast structural similarity (SSIM) on resized luminance planes in [0, 1]."""
    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        a = np.asarray(ia.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
        b = np.asarray(ib.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    var_a = float(a.var())
    var_b = float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return max(0.0, min(1.0, float(num / den))) if den > 0 else 0.0


def compute_local_feature_match(
    path_a: Path,
    path_b: Path,
    *,
    max_side: int = 640,
    ratio_thresh: float = 0.75,
    min_inliers: int = 15,
) -> dict[str, Any]:
    """Level 3B: SIFT (fallback ORB) + RANSAC homography check for sub-images and crops.

    Detects when an artwork is embedded inside a social-media screenshot, collage, or crop
    where global resized SSIM drops below threshold.
    """
    import cv2

    img_a = cv2.imread(str(path_a), cv2.IMREAD_GRAYSCALE)
    img_b = cv2.imread(str(path_b), cv2.IMREAD_GRAYSCALE)
    if img_a is None or img_b is None:
        return {"detector": "none", "good_matches": 0, "ransac_inliers": 0, "inlier_ratio": 0.0, "is_subimage_match": False}

    def _resize_max(im: np.ndarray) -> np.ndarray:
        h, w = im.shape[:2]
        if max(h, w) <= max_side:
            return im
        scale = max_side / float(max(h, w))
        return cv2.resize(im, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)

    img_a = _resize_max(img_a)
    img_b = _resize_max(img_b)

    if callable(getattr(cv2, "SIFT_create", None)):
        det_name = "SIFT"
        detector = cv2.SIFT_create(nfeatures=800)
        norm_type = cv2.NORM_L2
    else:
        det_name = "ORB"
        detector = cv2.ORB_create(nfeatures=800)
        norm_type = cv2.NORM_HAMMING

    kp_a, des_a = detector.detectAndCompute(img_a, None)
    kp_b, des_b = detector.detectAndCompute(img_b, None)
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return {"detector": det_name, "good_matches": 0, "ransac_inliers": 0, "inlier_ratio": 0.0, "is_subimage_match": False}

    matcher = cv2.BFMatcher(norm_type)
    knn = matcher.knnMatch(des_a, des_b, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    inliers = 0
    if len(good) >= 8:
        pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = int(mask.ravel().sum())

    ratio = round(inliers / float(max(1, len(good))), 4)
    return {
        "detector": det_name,
        "good_matches": len(good),
        "ransac_inliers": inliers,
        "inlier_ratio": ratio,
        "is_subimage_match": inliers >= int(min_inliers),
    }


def find_duplicates_3level(
    items: list[dict[str, Any]],
    *,
    embeddings: np.ndarray | None = None,
    phash_max_dist: int = 6,
    embed_min_sim: float = 0.90,
    ssim_confirm_threshold: float = 0.85,
    enable_sift_subcrop: bool = True,
    sift_min_inliers: int = 15,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run 3-level duplicate detection over `items` (each having `id` and `path`).

    Returns:
      - `confirmed_duplicates`: pairs confirmed via Level 1 (pHash) or Level 3 (SSIM).
      - `similar_distinct`: pairs retrieved by Level 2 (FAISS/embeddings) that failed Level 3
        SSIM verification (e.g. two different drawings of the same character).
    """
    valid: list[tuple[int, dict[str, Any], Path]] = []
    phashes: list[str] = []
    for idx, it in enumerate(items):
        p = Path(it["path"])
        if not p.is_file():
            continue
        try:
            ph = compute_phash(p)
        except Exception:
            continue
        valid.append((idx, it, p))
        phashes.append(ph)

    confirmed: list[dict[str, Any]] = []
    similar_distinct: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    # Level 1: pHash clustering
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            dist = phash_distance(phashes[i], phashes[j])
            if dist <= phash_max_dist:
                id_a = int(valid[i][1]["id"])
                id_b = int(valid[j][1]["id"])
                pair = (min(id_a, id_b), max(id_a, id_b))
                seen_pairs.add(pair)
                ssim = compute_ssim(valid[i][2], valid[j][2])
                confirmed.append({
                    "asset_a": id_a,
                    "asset_b": id_b,
                    "level": 1,
                    "phash_dist": dist,
                    "ssim": round(ssim, 4),
                    "verdict": "duplicate_confirmed",
                })

    # Level 2 (FAISS candidate retrieval) -> Level 3 (SSIM verification)
    if embeddings is not None and len(valid) >= 2:
        import faiss

        mat = np.asarray(embeddings, dtype=np.float32)
        if mat.shape[0] == len(items):
            sel_indices = [v[0] for v in valid]
            sub = mat[sel_indices].copy()
            faiss.normalize_L2(sub)
            index = faiss.IndexFlatIP(sub.shape[1])
            index.add(sub)
            k = min(top_k + 1, len(valid))
            sims, nbrs = index.search(sub, k)

            for i in range(len(valid)):
                for rank in range(1, k):
                    j = int(nbrs[i][rank])
                    sim = float(sims[i][rank])
                    if j < 0 or j == i or sim < embed_min_sim:
                        continue
                    id_a = int(valid[i][1]["id"])
                    id_b = int(valid[j][1]["id"])
                    pair = (min(id_a, id_b), max(id_a, id_b))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    ssim = compute_ssim(valid[i][2], valid[j][2])
                    entry = {
                        "asset_a": id_a,
                        "asset_b": id_b,
                        "level": 3,
                        "embed_sim": round(sim, 4),
                        "ssim": round(ssim, 4),
                    }
                    if ssim >= ssim_confirm_threshold:
                        entry["verdict"] = "duplicate_confirmed"
                        confirmed.append(entry)
                    elif enable_sift_subcrop:
                        local_m = compute_local_feature_match(
                            valid[i][2],
                            valid[j][2],
                            min_inliers=sift_min_inliers,
                        )
                        entry["ransac_inliers"] = local_m["ransac_inliers"]
                        entry["feature_detector"] = local_m["detector"]
                        if local_m["is_subimage_match"]:
                            entry["level"] = 3
                            entry["verdict"] = "subimage_or_crop_confirmed"
                            confirmed.append(entry)
                        else:
                            entry["verdict"] = "visually_similar_distinct"
                            similar_distinct.append(entry)
                    else:
                        entry["verdict"] = "visually_similar_distinct"
                        similar_distinct.append(entry)

    return {
        "scanned": len(valid),
        "confirmed_duplicates": confirmed,
        "similar_distinct": similar_distinct,
    }
