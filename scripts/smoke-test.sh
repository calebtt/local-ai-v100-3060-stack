#!/usr/bin/env bash
# Non-destructive /health and /v1/models check against a running llama-server.
# Does not start, stop, or unload any model.
set -euo pipefail
HOST="${HOST:-127.0.0.1}"
if [[ -n "${1:-}" ]]; then
  PORT="$1"
else
  PORT="${PORT:-}"
fi

if [[ -z "${PORT:-}" ]]; then
  # If a server is already running, use its port. Otherwise explain how to run this.
  if command -v python3 >/dev/null; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    PORT="$(python3 - "$ROOT" << 'PY' || true
import sys
sys.path.insert(0, sys.argv[1] + "/scripts")
import stacklib
servers = stacklib.running_servers()
ports = [s["port"] for s in servers if s.get("port")]
print(ports[0] if ports else "")
PY
)"
  fi
fi

if [[ -z "${PORT:-}" ]]; then
  echo "No running llama-server found. Start a config, then rerun:"
  echo "  ./scripts/smoke-test.sh 5010"
  exit 0
fi

URL="http://${HOST}:${PORT}"
echo "Checking $URL"
curl -sf -m 5 "$URL/health" >/dev/null
echo "OK: /health"
echo "OK: /v1/models"
curl -sf -m 5 "$URL/v1/models"
echo
echo "Smoke test passed for $URL"
