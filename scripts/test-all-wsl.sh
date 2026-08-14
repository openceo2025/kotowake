#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_dir"

python_bin="$repo_dir/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "KOTOWAKE test runner: missing executable $python_bin" >&2
  echo "Run this test entrypoint from WSL2 with the repository .venv installed." >&2
  exit 2
fi

export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"

"$python_bin" - <<'PY'
import importlib.util
import sys

required = ("pytest", "torch", "fugashi", "sentencepiece", "transformers")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print("KOTOWAKE test runner: missing WSL modules: " + ", ".join(missing), file=sys.stderr)
    print("Do not run Windows pip. Repair the WSL2 .venv instead.", file=sys.stderr)
    raise SystemExit(2)

print("KOTOWAKE test runner: WSL2 dependency preflight passed")
PY

exec "$python_bin" -m pytest -q "$@"
