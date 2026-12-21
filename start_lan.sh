#!/usr/bin/env bash
set -euo pipefail

# ChallanKarta Dual HTTP/HTTPS LAN + Cloudflare Launcher (macOS & Linux)
cd "$(dirname "$0")"

if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "Error: Python 3 is required. Please install Python 3.10+ first."
  exit 1
fi

echo "Starting ChallanKarta on macOS/Linux via $PY_BIN..."
exec "$PY_BIN" run_lan.py
