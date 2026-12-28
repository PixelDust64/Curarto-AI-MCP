#!/usr/bin/env python3
"""Standalone CLI endpoint for MediaPipe Face & Pose Landmarks (mediapipe.tasks)."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, collect_images, emit_output

TASK_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}


def _ensure_task(task_dir: Path, filename: str) -> Path:
    task_dir.mkdir(parents=True, exist_ok=True)
    path = task_dir / filename
    if not path.exists():
        urllib.request.urlretrieve(TASK_URLS[filename], path)
    return path


def main() -> int:
    ap = base_parser("Run MediaPipe Face & Pose Landmarks on image(s)")
    ap.add_argument("--task-dir", default=str(MODELS_DIR / "segmentation" / "mediapipe"))
    ap.add_argument("--mode", default="both", choices=["face", "pose", "both"])
    args = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    images = collect_images(args.input, recursive=args.recursive, limit=args.limit)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    task_dir = Path(args.task_dir)
    face_detector = None
    pose_detector = None

    if args.mode in ("face", "both"):
        face_path = _ensure_task(task_dir, "face_landmarker.task")
        face_detector = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
                num_faces=5,
            )
        )
    if args.mode in ("pose", "both"):
        pose_path = _ensure_task(task_dir, "pose_landmarker_lite.task")
        pose_detector = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
                num_poses=3,
            )
        )

    results = []
    for img_path in images:
        mp_img = mp.Image.create_from_file(str(img_path))
        entry: dict[str, object] = {"file": str(img_path)}
        if face_detector:
            fres = face_detector.detect(mp_img)
            entry["faces_detected"] = len(fres.face_landmarks)
            entry["face_landmarks_count"] = [len(lm) for lm in fres.face_landmarks]
        if pose_detector:
            pres = pose_detector.detect(mp_img)
            entry["poses_detected"] = len(pres.pose_landmarks)
            entry["pose_landmarks_count"] = [len(lm) for lm in pres.pose_landmarks]
        results.append(entry)

    emit_output(results, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
