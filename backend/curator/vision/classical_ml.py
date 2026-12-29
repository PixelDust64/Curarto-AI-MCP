"""Classical ML & Perceptual Hashing Services for CuratorAI (CPU-only).

Provides non-neural, fast CPU classifiers and perceptual hashing:
  - `random-forest-classifier`: Supervised RandomForestClassifier (scikit-learn)
  - `knn-embedding-classifier`: Supervised KNeighborsClassifier (scikit-learn)
  - `isolation-forest-anomaly`: Unsupervised IsolationForest outlier detector (scikit-learn)
  - `phash-perceptual-hash`:    64-bit pHash & dHash + Hamming near-duplicate clustering (imagehash)

All artifacts are persisted atomically under `workspace/models/classification/<model>/`
with interprocess file locks so concurrent UI/REST/MCP calls remain safe.
"""
from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps

from ..concurrency import BackendDecision, InterprocessFileLock, atomic_write_json
from ..db import jload, now_iso
from ..workspace import Workspace

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


class _JoblibModelCache:
    """Thread-safe in-memory joblib cache keyed by (resolved_path, st_mtime_ns, st_size).

    Cache hits are lock-free on the hot path (`stat()` + dict read). Cache misses
    serialize per-file loading via double-checked locking + InterprocessFileLock so
    concurrent `/predict` calls never read a partially written artifact.
    """

    def __init__(self) -> None:
        self._meta_lock = threading.Lock()
        self._load_locks: dict[str, threading.Lock] = {}
        self._entries: dict[str, tuple[tuple[int, int], Any]] = {}
        self.hits = 0
        self.misses = 0

    def get_or_load(self, model_path: Path, lock_path: Path) -> tuple[Any, bool]:
        resolved = str(model_path.resolve())
        st = model_path.stat()
        sig = (st.st_mtime_ns, st.st_size)

        cached = self._entries.get(resolved)
        if cached is not None and cached[0] == sig:
            self.hits += 1
            return cached[1], True

        with self._meta_lock:
            fl = self._load_locks.setdefault(resolved, threading.Lock())
        with fl:
            st2 = model_path.stat()
            sig2 = (st2.st_mtime_ns, st2.st_size)
            cached2 = self._entries.get(resolved)
            if cached2 is not None and cached2[0] == sig2:
                self.hits += 1
                return cached2[1], True
            with InterprocessFileLock(lock_path, timeout=15.0):
                bundle = joblib.load(model_path)
            self._entries[resolved] = (sig2, bundle)
            self.misses += 1
            return bundle, False

    def invalidate(self, model_path: Path) -> None:
        resolved = str(model_path.resolve())
        with self._meta_lock:
            self._entries.pop(resolved, None)

    def stats(self) -> dict[str, Any]:
        return {"hits": self.hits, "misses": self.misses, "cached_models": len(self._entries)}


def collect_image_files(paths_or_dirs: list[str | Path], *, limit: int = 2000) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for raw in paths_or_dirs:
        p = Path(raw).expanduser().resolve()
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            if p not in seen:
                seen.add(p)
                out.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in IMG_EXTS and child not in seen:
                    seen.add(child)
                    out.append(child)
                    if limit > 0 and len(out) >= limit:
                        return out
        if limit > 0 and len(out) >= limit:
            break
    return out


def collect_labeled_directory(dataset_dir: Path, *, max_per_class: int = 500) -> tuple[list[Path], list[str]]:
    """Scan `dataset_dir/<class_name>/*.{jpg,png,webp}` into `(paths, labels)`."""
    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    paths: list[Path] = []
    labels: list[str] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        cls_files = [p for p in sorted(sub.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if max_per_class > 0:
            cls_files = cls_files[:max_per_class]
        for f in cls_files:
            paths.append(f)
            labels.append(sub.name)
    return paths, labels


def extract_image_features(image_path: Path) -> np.ndarray:
    """Extract a compact 36-dim CPU visual & geometry feature vector for classical ML."""
    p = Path(image_path)
    size_kb = float(p.stat().st_size) / 1024.0 if p.is_file() else 0.0
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = float(im.width), float(im.height)
        small = im.resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0

    # Geometry (6)
    min_side = min(w, h)
    max_side = max(w, h)
    aspect = (w / h) if h > 0 else 1.0
    geom = np.array([w, h, min_side, max_side, aspect, size_kb], dtype=np.float32)

    # RGB mean & std (6)
    rgb_mean = arr.mean(axis=(0, 1))
    rgb_std = arr.std(axis=(0, 1))

    # Grayscale gradient / sharpness proxy (3)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    # Flat-border ratio (top/bottom 4px std — distinguishes screenshots/memes from photos)
    border_std = float(0.5 * (gray[:4, :].std() + gray[-4:, :].std()))
    tex = np.array([gx, gy, border_std], dtype=np.float32)

    # Coarse RGB histograms: 7 bins per channel (21)
    hists = []
    for c in range(3):
        hc, _ = np.histogram(arr[:, :, c], bins=7, range=(0.0, 1.0), density=True)
        hists.append(hc.astype(np.float32))

    return np.concatenate([geom, rgb_mean, rgb_std, tex, *hists], axis=0)


def _atomic_joblib_dump(obj: Any, target: Path, lock_path: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    with InterprocessFileLock(lock_path, timeout=30.0):
        try:
            joblib.dump(obj, tmp, compress=3)
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)


class ClassicalMLService:
    """Unified training & inference service for RF, KNN, Isolation Forest, and pHash."""

    def __init__(self, ws: Workspace, concurrency: Any = None):
        self.ws = ws
        self.concurrency = concurrency
        self.rf_dir = ws.p("models", "classification", "random-forest")
        self.knn_dir = ws.p("models", "classification", "knn")
        self.iforest_dir = ws.p("models", "classification", "isolation-forest")
        self.locks_dir = ws.p("state", "locks")
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        self.cache = _JoblibModelCache()

    def _effective_n_jobs(self) -> int:
        if self.concurrency is not None and hasattr(self.concurrency, "effective_internal_threads"):
            return max(1, int(self.concurrency.effective_internal_threads()))
        return max(1, min(2, (os.cpu_count() or 4) // 2))

    def _model_status(self, model_id: str, model_dir: Path) -> dict[str, Any]:
        model_file = model_dir / "model.joblib"
        meta_file = model_dir / "meta.json"
        meta = jload(meta_file.read_text(encoding="utf-8"), {}) if meta_file.is_file() else {}
        return {
            "id": model_id,
            "ready": model_file.is_file(),
            "model_path": str(model_file),
            "meta": meta,
        }

    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "cache": self.cache.stats(),
            "effective_n_jobs": self._effective_n_jobs(),
            "models": {
                "random-forest-classifier": self._model_status("random-forest-classifier", self.rf_dir),
                "knn-embedding-classifier": self._model_status("knn-embedding-classifier", self.knn_dir),
                "isolation-forest-anomaly": self._model_status("isolation-forest-anomaly", self.iforest_dir),
                "phash-perceptual-hash": {"id": "phash-perceptual-hash", "ready": True, "stateless": True},
            },
        }

    # ---- 1. Random Forest --------------------------------------------------
    def train_random_forest(
        self,
        *,
        dataset_dir: Path | None = None,
        samples: list[dict[str, Any]] | None = None,
        n_estimators: int = 200,
        max_depth: int | None = 16,
        max_per_class: int = 500,
    ) -> dict[str, Any]:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        t0 = time.perf_counter()
        if samples:
            paths = [Path(s["path"]).expanduser().resolve() for s in samples]
            labels = [str(s["label"]) for s in samples]
        elif dataset_dir is not None:
            paths, labels = collect_labeled_directory(dataset_dir, max_per_class=max_per_class)
        else:
            raise ValueError("Provide either dataset_dir or samples")

        if len(paths) < 4 or len(set(labels)) < 2:
            raise ValueError("Random Forest training requires at least 4 samples across >= 2 classes.")

        X = np.vstack([extract_image_features(p) for p in paths])
        y = np.array(labels)
        classes = sorted(set(labels))

        rf = RandomForestClassifier(
            n_estimators=max(10, int(n_estimators)),
            max_depth=max_depth,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=self._effective_n_jobs(),
        )

        # Compute CV metrics when every class has >= 2 samples
        min_cls = min(int(np.sum(y == c)) for c in classes)
        cv_acc = None
        cv_f1 = None
        if min_cls >= 2:
            n_splits = min(5, min_cls)
            preds = cross_val_predict(rf, X, y, cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42))
            cv_acc = round(float(accuracy_score(y, preds)), 4)
            cv_f1 = round(float(f1_score(y, preds, average="macro")), 4)

        rf.fit(X, y)
        bundle = {"model": rf, "classes": list(rf.classes_), "feature_dim": int(X.shape[1])}
        _atomic_joblib_dump(bundle, self.rf_dir / "model.joblib", self.locks_dir / "classical_rf.lock")
        self.cache.invalidate(self.rf_dir / "model.joblib")

        meta = {
            "model_id": "random-forest-classifier",
            "trained_at": now_iso(),
            "n_samples": int(len(paths)),
            "classes": list(rf.classes_),
            "feature_dim": int(X.shape[1]),
            "n_estimators": int(n_estimators),
            "max_depth": max_depth,
            "cv_accuracy": cv_acc,
            "cv_macro_f1": cv_f1,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        atomic_write_json(self.rf_dir / "meta.json", meta)
        return {"ok": True, **meta}

    def predict_random_forest(
        self,
        image_paths: list[Path],
        *,
        backend_decision: BackendDecision | None = None,
    ) -> dict[str, Any]:
        model_file = self.rf_dir / "model.joblib"
        if not model_file.is_file():
            raise FileNotFoundError(f"Random Forest model not trained yet: {model_file}")
        t0 = time.perf_counter()
        bundle, cache_hit = self.cache.get_or_load(model_file, self.locks_dir / "classical_rf.lock")
        rf = bundle["model"]
        classes = list(bundle["classes"])

        X = np.vstack([extract_image_features(p) for p in image_paths])
        probs = rf.predict_proba(X)
        items = []
        for idx, p in enumerate(image_paths):
            row = probs[idx]
            ranked = sorted(
                [{"category": classes[c], "prob": round(float(row[c]), 4)} for c in range(len(classes))],
                key=lambda x: x["prob"],
                reverse=True,
            )
            items.append(
                {
                    "file": str(p),
                    "predicted_category": ranked[0]["category"],
                    "confidence": ranked[0]["prob"],
                    "ranked_categories": ranked[:5],
                }
            )
        return {
            "ok": True,
            "model_id": "random-forest-classifier",
            "cache_hit": cache_hit,
            "backend": backend_decision.to_dict() if backend_decision else {"backend_used": "cpu", "device": "cpu", "fallback_used": False, "reason": "CPU default", "fallback_reason": "", "vram_reserved_mb": 0},
            "count": len(items),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "items": items,
        }

    # ---- 2. K-Nearest Neighbors (KNN) --------------------------------------
    def train_knn(
        self,
        *,
        dataset_dir: Path | None = None,
        samples: list[dict[str, Any]] | None = None,
        n_neighbors: int = 5,
        metric: str = "cosine",
        max_per_class: int = 500,
    ) -> dict[str, Any]:
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        t0 = time.perf_counter()
        if samples:
            paths = [Path(s["path"]).expanduser().resolve() for s in samples]
            labels = [str(s["label"]) for s in samples]
        elif dataset_dir is not None:
            paths, labels = collect_labeled_directory(dataset_dir, max_per_class=max_per_class)
        else:
            raise ValueError("Provide either dataset_dir or samples")

        if len(paths) < 4 or len(set(labels)) < 2:
            raise ValueError("KNN training requires at least 4 samples across >= 2 classes.")

        X = np.vstack([extract_image_features(p) for p in paths])
        y = np.array(labels)
        classes = sorted(set(labels))
        k = max(1, min(int(n_neighbors), len(paths) - 1))

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k, metric=metric, weights="distance")),
            ]
        )

        min_cls = min(int(np.sum(y == c)) for c in classes)
        cv_acc = None
        cv_f1 = None
        if min_cls >= 2 and (len(paths) - max(1, len(paths) // min(5, min_cls))) >= k:
            n_splits = min(5, min_cls)
            preds = cross_val_predict(pipe, X, y, cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42))
            cv_acc = round(float(accuracy_score(y, preds)), 4)
            cv_f1 = round(float(f1_score(y, preds, average="macro")), 4)

        pipe.fit(X, y)
        knn_step = pipe.named_steps["knn"]
        bundle = {"model": pipe, "classes": list(knn_step.classes_), "feature_dim": int(X.shape[1]), "k": k}
        _atomic_joblib_dump(bundle, self.knn_dir / "model.joblib", self.locks_dir / "classical_knn.lock")
        self.cache.invalidate(self.knn_dir / "model.joblib")

        meta = {
            "model_id": "knn-embedding-classifier",
            "trained_at": now_iso(),
            "n_samples": int(len(paths)),
            "classes": list(knn_step.classes_),
            "n_neighbors": k,
            "metric": metric,
            "cv_accuracy": cv_acc,
            "cv_macro_f1": cv_f1,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        atomic_write_json(self.knn_dir / "meta.json", meta)
        return {"ok": True, **meta}

    def predict_knn(
        self,
        image_paths: list[Path],
        *,
        backend_decision: BackendDecision | None = None,
    ) -> dict[str, Any]:
        model_file = self.knn_dir / "model.joblib"
        if not model_file.is_file():
            raise FileNotFoundError(f"KNN model not trained yet: {model_file}")
        t0 = time.perf_counter()
        bundle, cache_hit = self.cache.get_or_load(model_file, self.locks_dir / "classical_knn.lock")
        pipe = bundle["model"]
        classes = list(bundle["classes"])

        X = np.vstack([extract_image_features(p) for p in image_paths])
        X_scaled = pipe.named_steps["scaler"].transform(X)
        knn_step = pipe.named_steps["knn"]

        use_gpu = bool(backend_decision and backend_decision.backend == "gpu")
        if use_gpu:
            import torch

            dev = torch.device(backend_decision.device if backend_decision else "cuda:0")
            train_X = np.asarray(knn_step._fit_X, dtype=np.float32)
            train_y = np.asarray(knn_step._y, dtype=np.int64)
            k = int(knn_step.n_neighbors)
            t_train = torch.from_numpy(train_X).to(dev)
            t_query = torch.from_numpy(np.asarray(X_scaled, dtype=np.float32)).to(dev)
            try:
                if str(knn_step.metric) == "cosine":
                    t_train_n = t_train / t_train.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    t_query_n = t_query / t_query.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    dist_mat = (1.0 - (t_query_n @ t_train_n.T)).clamp(min=0.0)
                else:
                    dist_mat = torch.cdist(t_query, t_train, p=2.0)
                top_d, top_idx = torch.topk(dist_mat, k=min(k, train_X.shape[0]), dim=1, largest=False)
                top_d_np = top_d.detach().cpu().numpy()
                top_idx_np = top_idx.detach().cpu().numpy()
            finally:
                del t_train, t_query
            probs = np.zeros((len(image_paths), len(classes)), dtype=np.float64)
            dists = top_d_np[:, :1]
            for i in range(len(image_paths)):
                w = 1.0 / np.maximum(top_d_np[i], 1e-6)
                for nbr_pos, nbr_i in enumerate(top_idx_np[i]):
                    probs[i, int(train_y[nbr_i])] += w[nbr_pos]
                probs[i] /= max(probs[i].sum(), 1e-9)
        else:
            probs = pipe.predict_proba(X)
            dists, _ = knn_step.kneighbors(X_scaled, n_neighbors=1)

        items = []
        for idx, p in enumerate(image_paths):
            row = probs[idx]
            ranked = sorted(
                [{"category": classes[c], "prob": round(float(row[c]), 4)} for c in range(len(classes))],
                key=lambda x: x["prob"],
                reverse=True,
            )
            items.append(
                {
                    "file": str(p),
                    "predicted_category": ranked[0]["category"],
                    "confidence": ranked[0]["prob"],
                    "nearest_distance": round(float(dists[idx][0]), 4),
                    "ranked_categories": ranked[:5],
                }
            )
        return {
            "ok": True,
            "model_id": "knn-embedding-classifier",
            "cache_hit": cache_hit,
            "backend": backend_decision.to_dict() if backend_decision else {"backend_used": "cpu", "device": "cpu", "fallback_used": False, "reason": "CPU default", "fallback_reason": "", "vram_reserved_mb": 0},
            "count": len(items),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "items": items,
        }

    # ---- 3. Isolation Forest (Unsupervised Anomaly Detection) --------------
    def train_isolation_forest(
        self,
        *,
        image_paths: list[Path],
        contamination: float = 0.05,
        n_estimators: int = 200,
    ) -> dict[str, Any]:
        from sklearn.ensemble import IsolationForest
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        t0 = time.perf_counter()
        if len(image_paths) < 5:
            raise ValueError("Isolation Forest training requires at least 5 images.")

        X = np.vstack([extract_image_features(p) for p in image_paths])
        cont = max(0.001, min(0.49, float(contamination)))
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=max(20, int(n_estimators)),
                        contamination=cont,
                        random_state=42,
                        n_jobs=self._effective_n_jobs(),
                    ),
                ),
            ]
        )
        pipe.fit(X)
        preds = pipe.predict(X)
        anomalies = int(np.sum(preds == -1))

        bundle = {"model": pipe, "feature_dim": int(X.shape[1]), "contamination": cont}
        _atomic_joblib_dump(bundle, self.iforest_dir / "model.joblib", self.locks_dir / "classical_iforest.lock")
        self.cache.invalidate(self.iforest_dir / "model.joblib")

        meta = {
            "model_id": "isolation-forest-anomaly",
            "trained_at": now_iso(),
            "n_samples": int(len(image_paths)),
            "contamination": cont,
            "n_estimators": int(n_estimators),
            "train_anomalies_flagged": anomalies,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        atomic_write_json(self.iforest_dir / "meta.json", meta)
        return {"ok": True, **meta}

    def predict_isolation_forest(
        self,
        image_paths: list[Path],
        *,
        backend_decision: BackendDecision | None = None,
    ) -> dict[str, Any]:
        model_file = self.iforest_dir / "model.joblib"
        if not model_file.is_file():
            raise FileNotFoundError(f"Isolation Forest model not trained yet: {model_file}")
        t0 = time.perf_counter()
        bundle, cache_hit = self.cache.get_or_load(model_file, self.locks_dir / "classical_iforest.lock")
        pipe = bundle["model"]

        X = np.vstack([extract_image_features(p) for p in image_paths])
        preds = pipe.predict(X)  # 1 = normal, -1 = anomaly
        scores = pipe.decision_function(X)  # lower = more anomalous

        items = []
        for idx, p in enumerate(image_paths):
            is_anom = int(preds[idx]) == -1
            items.append(
                {
                    "file": str(p),
                    "is_anomaly": is_anom,
                    "label": "anomaly" if is_anom else "normal",
                    "anomaly_score": round(float(-scores[idx]), 4),
                }
            )
        return {
            "ok": True,
            "model_id": "isolation-forest-anomaly",
            "cache_hit": cache_hit,
            "backend": backend_decision.to_dict() if backend_decision else {"backend_used": "cpu", "device": "cpu", "fallback_used": False, "reason": "CPU default", "fallback_reason": "", "vram_reserved_mb": 0},
            "count": len(items),
            "anomalies_count": sum(1 for it in items if it["is_anomaly"]),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "items": items,
        }

    # ---- 4. Perceptual Hash (pHash / dHash + Near-Duplicate Clusters) ------
    def compute_phash(
        self,
        image_paths: list[Path],
        *,
        hash_size: int = 8,
        hamming_threshold: int = 8,
        cluster_duplicates: bool = True,
    ) -> dict[str, Any]:
        import imagehash

        t0 = time.perf_counter()
        items = []
        parsed_hashes: list[Any] = []
        for p in image_paths:
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                ph = imagehash.phash(rgb, hash_size=hash_size)
                dh = imagehash.dhash(rgb, hash_size=hash_size)
                w, h = rgb.size
            parsed_hashes.append(ph)
            items.append(
                {
                    "file": str(p),
                    "width": int(w),
                    "height": int(h),
                    "phash": str(ph),
                    "dhash": str(dh),
                }
            )

        clusters: list[list[str]] = []
        if cluster_duplicates and len(items) >= 2:
            parent = list(range(len(items)))

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    if (parsed_hashes[i] - parsed_hashes[j]) <= hamming_threshold:
                        ri, rj = find(i), find(j)
                        if ri != rj:
                            parent[rj] = ri

            groups: dict[int, list[str]] = {}
            for i, it in enumerate(items):
                groups.setdefault(find(i), []).append(it["file"])
            clusters = [g for g in groups.values() if len(g) > 1]

        return {
            "ok": True,
            "model_id": "phash-perceptual-hash",
            "backend": {"backend_used": "cpu", "device": "cpu", "fallback_used": False, "reason": "pHash is lightweight CPU-native (GPU transfer overhead > compute)", "fallback_reason": "", "vram_reserved_mb": 0},
            "count": len(items),
            "hash_size": int(hash_size),
            "hamming_threshold": int(hamming_threshold),
            "duplicate_clusters": clusters,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "items": items,
        }
