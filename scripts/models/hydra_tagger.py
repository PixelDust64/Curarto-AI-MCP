#!/usr/bin/env python3
"""Standalone CLI endpoint for RedRocket Hydra 3.5 tagger."""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODELS_DIR, base_parser, resolve_device


def main() -> int:
    ap = base_parser("Run RedRocket Hydra 3.5 tagger on image(s) or folder")
    ap.add_argument("--hydra-dir", default=str(MODELS_DIR / "tagging" / "hydra-3.5"))
    ap.add_argument("-b", "--batch-size", type=int, default=16)
    ap.add_argument("-w", "--workers", type=int, default=2)
    ap.add_argument("-k", "--keep", default="none", choices=["none", "unknown", "all", "skip"])
    ap.add_argument("-t", "--threshold", type=float, default=0.35, help="Tag threshold when using --json")
    ap.add_argument("-o", "--output-csv", default="", help="Write CSV to path (or '-' for stdout) instead of .txt sidecars")
    args = ap.parse_args()

    hydra_dir = Path(args.hydra_dir)
    device = resolve_device(args.device)
    target = str(Path(args.input).resolve())

    cmd = [
        sys.executable,
        str(hydra_dir / "inference.py"),
        "-b", str(args.batch_size),
        "-w", str(args.workers),
        "-d", device,
        "-k", args.keep,
    ]
    if args.recursive:
        cmd.append("-r")

    if args.json and not args.output_csv:
        cmd.extend(["-o", "-", "--", target])
        proc = subprocess.run(cmd, cwd=str(hydra_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr or proc.stdout, file=sys.stderr)
            return proc.returncode
        results = []
        reader = csv.reader(io.StringIO(proc.stdout))
        header = next(reader, None)
        if header and len(header) > 1:
            tag_names = [h.replace("_", " ") for h in header[1:]]
            for row in reader:
                if not row:
                    continue
                fpath = row[0]
                matched = []
                for idx, val in enumerate(row[1:]):
                    try:
                        sc = float(val)
                    except ValueError:
                        continue
                    if sc >= args.threshold and idx < len(tag_names):
                        matched.append((tag_names[idx], round(sc, 4)))
                matched.sort(key=lambda x: x[1], reverse=True)
                results.append({
                    "file": fpath,
                    "tags": ", ".join(t for t, _ in matched),
                    "scores": dict(matched[:40]),
                })
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if args.output_csv:
        cmd.extend(["-o", args.output_csv])
    cmd.extend(["--", target])
    return subprocess.run(cmd, cwd=str(hydra_dir)).returncode


if __name__ == "__main__":
    raise SystemExit(main())
