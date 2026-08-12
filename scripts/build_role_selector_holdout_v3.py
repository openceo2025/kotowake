"""Create the fresh, selector-only holdout used by the one-shot M3 run."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_role_corpus_v3 import ROLES, _case, _baseline_jir
from kotowake.v2.corpus.provenance import ast_family_id
from kotowake.v2.dataset import V2Example, validate_example

OUTPUT = ROOT / "examples/role_selector_holdout_v3.jsonl"
SCHEMA = "role-selector-holdout-v3"


def build_rows() -> list[dict]:
    rows: list[dict] = []
    ordinal = 300
    for role in ROLES:
        # New R4 roots are disjoint from every R3 train/tune root.
        roots = ["R4" + predicate[2:] for predicate in __import__("build_role_corpus_v3")._roots(role)[30:35]]
        for index, predicate in zip(range(30, 35), roots):
            for variant in (0, 1):
                case = _case(role, predicate, index, variant, ordinal)
                case = {key: str(value).replace("R3", "R4") if isinstance(value, str) else value for key, value in case.items()}
                family = ast_family_id(case["target_jir"])
                metadata = {
                    "annotation_contract": "jir-annotation-contract.v1+R6",
                    "schema_version": SCHEMA,
                    "candidate_id": "holdout3-" + hashlib.sha256((case["id"] + case["input"]).encode("utf-8")).hexdigest()[:24],
                    "source_example_id": case["id"],
                    "root_example_id": case["id"],
                    "ast_family_id": family,
                    "source_dataset": SCHEMA,
                    "source_split": "selector_holdout_v3",
                    "eval_split": "selector_holdout_v3",
                    "mechanical_checks": {
                        "role": role,
                        "predicate_root": case["predicate_root"],
                        "surface_type": case["surface_type"],
                        "rule_jir": _baseline_jir(case["target_jir"], role),
                    },
                    "corpus_tier": "frozen_eval",
                    "review_status": "sealed",
                    "review_method": "authoring_contract_v3",
                    "generated_at": "2026-08-11T00:00:00Z",
                }
                example = V2Example.from_jir(example_id=case["id"], input=case["input"], target_jir=case["target_jir"], metadata=metadata)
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
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    print("fresh selector holdout v3 written", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
