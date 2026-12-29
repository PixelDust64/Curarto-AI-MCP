#!/usr/bin/env python3
"""Ready-to-use end-to-end training & inference sequence for CuratorAI classical ML models.

Sequence:
  1. pHash / dHash deduplication check on the dataset
  2. Isolation Forest unsupervised fit + outlier scoring
  3. Random Forest supervised training (labeled subfolders) + sample inference
  4. KNN supervised training (labeled subfolders) + sample inference

Usage:
  ./.venv/bin/python scripts/run_classical_ml_sequence.py --dataset-dir /path/to/prefly_by_category
  ./.venv/bin/python scripts/run_classical_ml_sequence.py --dataset-dir /path/to/labeled --test-dir /path/to/test --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from curator.config import Settings
from curator.vision.classical_ml import ClassicalMLService, collect_image_files
from curator.workspace import Workspace


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full classical ML train + predict sequence (pHash -> IForest -> RF -> KNN).")
    ap.add_argument("--dataset-dir", required=True, help="Directory with labeled subfolders (<class>/*.jpg)")
    ap.add_argument("--test-dir", default="", help="Optional separate test directory/file (defaults to sample from dataset)")
    ap.add_argument("--workspace", default="", help="Optional workspace path")
    ap.add_argument("--max-per-class", type=int, default=200)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--n-neighbors", type=int, default=5)
    ap.add_argument("--contamination", type=float, default=0.05)
    ap.add_argument("--hamming-threshold", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    ws = Workspace(Settings(Path(args.workspace).resolve() if args.workspace else None))
    ws.ensure()
    svc = ClassicalMLService(ws)

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    all_images = collect_image_files([dataset_dir], limit=2000)
    test_images = (
        collect_image_files([Path(args.test_dir)], limit=50)
        if args.test_dir
        else all_images[: min(10, len(all_images))]
    )

    phash_res = svc.compute_phash(test_images, hamming_threshold=args.hamming_threshold)
    iforest_train = svc.train_isolation_forest(image_paths=all_images, contamination=args.contamination, n_estimators=args.n_estimators)
    iforest_pred = svc.predict_isolation_forest(test_images)

    rf_train = svc.train_random_forest(dataset_dir=dataset_dir, n_estimators=args.n_estimators, max_per_class=args.max_per_class)
    rf_pred = svc.predict_random_forest(test_images)

    knn_train = svc.train_knn(dataset_dir=dataset_dir, n_neighbors=args.n_neighbors, max_per_class=args.max_per_class)
    knn_pred = svc.predict_knn(test_images)

    summary = {
        "ok": True,
        "workspace": str(ws.root),
        "dataset_images": len(all_images),
        "test_images": len(test_images),
        "steps": {
            "1_phash": {
                "count": phash_res["count"],
                "duplicate_clusters": len(phash_res["duplicate_clusters"]),
                "latency_ms": phash_res["latency_ms"],
            },
            "2_isolation_forest": {
                "train": iforest_train,
                "predict_anomalies": iforest_pred["anomalies_count"],
                "predict_latency_ms": iforest_pred["latency_ms"],
            },
            "3_random_forest": {
                "train": rf_train,
                "sample_predictions": rf_pred["items"][:5],
            },
            "4_knn": {
                "train": knn_train,
                "sample_predictions": knn_pred["items"][:5],
            },
        },
    }
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"=== Classical ML Sequence Completed ({len(all_images)} train / {len(test_images)} test) ===")
        print(f"1. pHash            : {phash_res['count']} hashed, {len(phash_res['duplicate_clusters'])} dup cluster(s) ({phash_res['latency_ms']} ms)")
        print(f"2. Isolation Forest : {iforest_train['train_anomalies_flagged']} train anomalies, {iforest_pred['anomalies_count']} test anomalies")
        print(f"3. Random Forest    : classes={rf_train['classes']} | cv_acc={rf_train['cv_accuracy']} | cv_f1={rf_train['cv_macro_f1']}")
        print(f"4. KNN              : k={knn_train['n_neighbors']} | cv_acc={knn_train['cv_accuracy']} | cv_f1={knn_train['cv_macro_f1']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
