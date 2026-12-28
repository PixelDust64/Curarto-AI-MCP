#!/usr/bin/env bash
# Inicia o curator garantindo automaticamente que o ambiente, dependências,
# ferramentas de IA/scraping, integridade do banco e frontend estejam instalados.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh

if ! curator_activate 2>/dev/null; then
  echo "==> First-run detected: creating environment and installing all dependencies..."
  ./install.sh
  curator_activate
fi

# Garante que todos os pacotes (PyTorch CUDA/CPU, ONNX, Hydra, YOLO/SAM, Scrapers) estejam instalados
if [ "${CURATOR_SKIP_BOOTSTRAP:-0}" != "1" ]; then
  python scripts/bootstrap.py ensure
fi

if [ ! -f frontend/dist/index.html ] && command -v npm >/dev/null 2>&1; then
  (cd frontend && npm install --no-audit --no-fund && npm run build)
fi

export PATH="$PWD/workspace/tools/bin:$PATH"
PORT="${CURATOR_PORT:-7870}"
if command -v ss >/dev/null 2>&1 && ss -tln "sport = :$PORT" 2>/dev/null | grep -q ":$PORT"; then
  echo "==> Port $PORT is already in use — stopping previous curator instance..."
  ./stop.sh "$PORT" || true
fi
exec python -m curator --host "${CURATOR_HOST:-0.0.0.0}" --port "$PORT" "$@"
