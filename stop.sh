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

CURATOR_PIDS=""
for pid in $PIDS; do
  cmd=""
  if [ -r "/proc/$pid/cmdline" ]; then
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
  else
    cmd=$(ps -p "$pid" -o args= 2>/dev/null || true)
  fi
  if printf '%s' "$cmd" | grep -qiE '(^|[ /])curator(\b|$)|-m[[:space:]]+curator|curator\.app:app'; then
    CURATOR_PIDS="${CURATOR_PIDS:+$CURATOR_PIDS }$pid"
  else
    echo "Skipping PID $pid on port $PORT (not a curator process: ${cmd:-unknown})." >&2
  fi
done

if [ -z "$CURATOR_PIDS" ]; then
  echo "No curator process listening on port $PORT."
  exit 0
fi

for pid in $CURATOR_PIDS; do kill -TERM "$pid" 2>/dev/null || true; done
sleep 2
for pid in $CURATOR_PIDS; do kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true; done
echo "curator stopped."
