#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${1:-8787}"
GUFO_URL="${2:-http://127.0.0.1:8094}"
exec python3 "${DIR}/server.py" --host 127.0.0.1 --port "${PORT}" --gufo-url "${GUFO_URL}"
