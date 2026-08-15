#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python scripts/chat_server.py --host 127.0.0.1 --port "${PORT:-8765}"
