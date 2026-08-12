"""Seal selector holdout v4 without opening it in the measurement runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from kotowake.v2.eval_boundaries import build_boundary_manifest

DATA = ROOT / "examples/role_selector_holdout_v4.jsonl"
BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/selector_holdout_v4.boundary.json"


def main() -> int:
    if BOUNDARY.exists():
        raise FileExistsError(BOUNDARY)
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    manifest = build_boundary_manifest(
        rows, role="frozen", dataset_id="selector_holdout_v4",
        source_sha256="sha256:" + digest,
    )
    BOUNDARY.parent.mkdir(parents=True, exist_ok=True)
    BOUNDARY.write_text(
        json.dumps(manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(manifest.manifest_sha256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
