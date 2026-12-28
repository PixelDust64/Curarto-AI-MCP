#!/usr/bin/env bash
# Utilitário único de diagnóstico e reparo (substitui múltiplos scripts separados):
#   ./repair.sh [all | status | torch | onnx | hydra | db | scrapers | gpu]
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
curator_activate

TARGET="${1:-all}"
case "$TARGET" in
  all)      python scripts/bootstrap.py repair-all ;;
  status)   python scripts/bootstrap.py status ;;
  torch)    python scripts/bootstrap.py repair-torch ;;
  onnx)     python scripts/bootstrap.py repair-onnx ;;
  hydra)    python scripts/bootstrap.py repair-hydra ;;
  db)       python scripts/bootstrap.py repair-db ;;
  scrapers) python scripts/bootstrap.py repair-scrapers ;;
  gpu)      python -m curator.hardware --benchmark ;;
  test)     pytest tests -v ;;
  *)
    echo "Usage: ./repair.sh [all|status|torch|onnx|hydra|db|scrapers|gpu|test]"
    exit 2
    ;;
esac
