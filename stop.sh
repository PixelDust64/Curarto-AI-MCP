#!/usr/bin/env bash
set -euo pipefail
PORT="${1:-${CURATOR_PORT:-7870}}"
PIDS=""
if command -v lsof >/dev/null 2>&1; then
  PIDS=$(lsof -tiTCP:"$PORT" -sTCP:LISTEN || true)
elif command -v fuser >/dev/null 2>&1; then
  PIDS=$(fuser "$PORT/tcp" 2>/dev/null || true)
elif command -v ss >/dev/null 2>&1; then
  PIDS=$(ss -tlnp "sport = :$PORT" 2>/dev/null | grep -oP 'pid=\K[0-9]+' | sort -u || true)
fi
if [ -z "$PIDS" ]; then echo "No curator process listening on port $PORT."; exit 0; fi
for pid in $PIDS; do kill -TERM "$pid" 2>/dev/null || true; done
sleep 2
for pid in $PIDS; do kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true; done
echo "curator stopped."
