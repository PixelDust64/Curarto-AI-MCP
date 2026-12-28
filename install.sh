#!/usr/bin/env bash
# Instala/atualiza TODO o ambiente do curator (core, scrapers, PyTorch CUDA/CPU,
# HuggingFace/SigLIP/FAISS, Hydra pyvips/libvips, YOLO/SAM/MediaPipe/OCR, ONNX Runtime GPU/CPU e frontend).
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh

BACKEND="$(curator_resolve_backend)"
echo "==> curator install | backend: $BACKEND"

case "$BACKEND" in
  conda)
    base="$(_curator_find_conda)"
    # shellcheck source=/dev/null
    source "$base/etc/profile.d/conda.sh"
    if conda env list | awk '{print $1}' | grep -Fxq "$CURATOR_ENV_NAME"; then
      conda env update -n "$CURATOR_ENV_NAME" -f environment.yml --prune
    else
      conda env create -n "$CURATOR_ENV_NAME" -f environment.yml
    fi
    ;;
  uv)
    if [ ! -x .venv/bin/python ]; then
      uv venv .venv --python 3.11 --seed
    fi
    ;;
  *)
    echo "[ERROR] Install Miniforge (conda) or uv first."; exit 1 ;;
esac

curator_activate
python scripts/bootstrap.py install

if command -v npm >/dev/null 2>&1; then
  (cd frontend && npm install --no-audit --no-fund && npm run build)
fi

python -m curator.hardware
echo "==> Environment ready. Run ./run.sh to start curator."
