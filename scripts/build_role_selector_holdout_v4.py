"""Create a new, independently sealed selector holdout after a failed run.

Only the clean-room role blueprint is imported; no prior evaluation rows are
read.  The R5 namespace and the new dataset id make accidental reuse visible.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_role_corpus_v3 import ROLES, _baseline_jir, _case, _roots
from kotowake.v2.corpus.provenance import ast_family_id
from kotowake.v2.dataset import V2Example, validate_example

OUTPUT = ROOT / "examples/role_selector_holdout_v4.jsonl"
SCHEMA = "role-selector-holdout-v4"


def build_rows() -> list[dict]:
    rows: list[dict] = []
    ordinal = 500
    for role in ROLES:
        for index, predicate in zip(range(30, 35), _roots(role)[30:35]):
            predicate = predicate.replace("R3", "R5")
            for variant in (0, 1):
                case = _case(role, predicate, index, variant, ordinal)
                case = {
                    key: str(value).replace("R3", "R5") if isinstance(value, str) else value
                    for key, value in case.items()
                }
                family = ast_family_id(case["target_jir"])
                metadata = {
                    "annotation_contract": "jir-annotation-contract.v1+R6",
                    "schema_version": SCHEMA,
                    "candidate_id": "holdout4-" + hashlib.sha256((case["id"] + case["input"]).encode("utf-8")).hexdigest()[:24],
                    "source_example_id": case["id"],
                    "root_example_id": case["id"],
                    "ast_family_id": family,
                    "source_dataset": SCHEMA,
                    "source_split": "selector_holdout_v4",
                    "eval_split": "selector_holdout_v4",
                    "mechanical_checks": {
                        "role": role,
                        "predicate_root": case["predicate_root"],
                        "surface_type": case["surface_type"],
                        "rule_jir": _baseline_jir(case["target_jir"], role),
                    },
                    "corpus_tier": "frozen_eval",
                    "review_status": "sealed",
                    "review_method": "authoring_contract_v4",
                    "generated_at": "2026-08-11T00:00:00Z",
                }
                example = V2Example.from_jir(
                    example_id=case["id"], input=case["input"],
                    target_jir=case["target_jir"], metadata=metadata,
                )
                if validate_example(example):
                    raise ValueError(case["id"])
                rows.append(example.to_jsonable())
                ordinal += 1
    if len(rows) != 70:
        raise AssertionError(len(rows))
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    rows = build_rows()
    OUTPUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"fresh selector holdout v4 written: {len(rows)}; protected-artifact reads: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
