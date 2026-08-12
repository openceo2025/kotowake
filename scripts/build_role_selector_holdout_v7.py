"""Create the fresh v7 selector holdout from the v5 clean-room blueprint."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_role_corpus_v4 import ROLES, _manifest, _roots, _row

OUTPUT = ROOT / "examples/role_selector_holdout_v7.jsonl"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    rows = []
    ordinal = 700
    for role in ROLES:
        for index, stem in enumerate(_roots(role)[25:30], start=25):
            for variant in (0, 1):
                row = _row(role, stem, index, variant, ordinal)
                metadata = row["metadata"]
                metadata["schema_version"] = "role-selector-holdout-v7"
                metadata["source_dataset"] = "role-selector-holdout-v7"
                metadata["source_split"] = "selector_holdout_v7"
                metadata["eval_split"] = "selector_holdout_v7"
                metadata["corpus_tier"] = "frozen_eval"
                metadata["review_status"] = "sealed"
                metadata["review_method"] = "independent-role-frame-v5"
                metadata["candidate_id"] = "holdout7-" + hashlib.sha256(
                    (row["id"] + row["input"]).encode("utf-8")
                ).hexdigest()[:24]
                rows.append(row)
                ordinal += 1
    if len(rows) != 70:
        raise AssertionError(len(rows))
    OUTPUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    from kotowake.v2.eval_boundaries import build_boundary_manifest
    boundary = build_boundary_manifest(
        rows, role="frozen", dataset_id="role_selector_holdout_v7",
        source_sha256="sha256:" + digest,
    )
    path = ROOT / "docs/evaluation/v2-boundaries/role_selector_holdout_v7.boundary.json"
    path.write_text(json.dumps(boundary.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"fresh selector holdout v7: {len(rows)}; {boundary.manifest_sha256}; protected-artifact reads: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
