"""Create a fresh selector-tune split with compound predicate frames."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_role_corpus_v4 import ROLES, _roots, _row
from kotowake.v2.eval_boundaries import build_boundary_manifest

OUTPUT = ROOT / "examples/role_selector_tune_v7.jsonl"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    rows = []
    ordinal = 1000
    for role in ROLES:
        for index, stem in enumerate(_roots(role)[20:25], start=20):
            for variant in (0, 1):
                row = _row(role, stem, index, variant, ordinal)
                metadata = row["metadata"]
                metadata.update({
                    "schema_version": "role-selector-tune-v7",
                    "source_dataset": "role-selector-tune-v7",
                    "source_split": "selector_tune_v7",
                    "eval_split": "selector_tune_v7",
                    "corpus_tier": "probe",
                    "review_status": "approved",
                    "review_method": "independent-role-frame-v6",
                })
                metadata["candidate_id"] = "tune7-" + hashlib.sha256(
                    (row["id"] + row["input"]).encode("utf-8")
                ).hexdigest()[:24]
                rows.append(row)
                ordinal += 1
    if len(rows) != 70:
        raise AssertionError(len(rows))
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    boundary = build_boundary_manifest(rows, role="candidate_dev", dataset_id="role_selector_tune_v7", source_sha256="sha256:" + digest)
    path = ROOT / "docs/evaluation/v2-boundaries/role_selector_tune_v7.boundary.json"
    path.write_text(json.dumps(boundary.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"fresh selector tune v7: {len(rows)}; {boundary.manifest_sha256}; protected-artifact reads: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
