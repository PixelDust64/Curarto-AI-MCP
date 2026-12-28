#!/usr/bin/env bash
# Starts the CuratorAI MCP server over stdio (default) or HTTP (`./mcp.sh --transport http --port 7871`).
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
curator_activate
exec python -m curator mcp "$@"
