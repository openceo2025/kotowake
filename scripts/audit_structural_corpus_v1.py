"""Read-only preflight for the P4-109 structural corpus.

The holdout JSONL is intentionally not opened.  Its boundary manifest is
authenticated, while candidate reachability and split checks run on train,
candidate-dev, and selector-tune only.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.v2.eval_boundaries import load_boundary_manifest
from kotowake.v2.eval_policy import resolve
from kotowake.v2.structural_candidates import generate_structural_candidates


NON_HOLDOUT = (
    "structural-corpus-v1-train",
    "structural-candidate-dev-v1",
    "structural-selector-tune-v1",
)


def _rows(policy_name: str) -> list[dict]:
    path = resolve(policy_name).resolved_dataset()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit() -> dict:
    loaded = {name: _rows(name) for name in NON_HOLDOUT}
    all_rows = [row for rows in loaded.values() for row in rows]
    root_values = [row["metadata"]["root_example_id"] for row in all_rows]
    ast_values = [row["metadata"]["ast_family_id"] for row in all_rows]
    predicates = [row["metadata"]["mechanical_checks"]["predicate_root"] for row in all_rows]
    overlaps = {
        "root": len(root_values) - len(set(root_values)),
        "ast_family": len(ast_values) - len(set(ast_values)),
        "predicate": len(predicates) - len(set(predicates)),
    }
    reachability = []
    for row in all_rows:
        checks = row["metadata"]["mechanical_checks"]
        candidates = generate_structural_candidates(row["id"], row["input"], checks["rule_jir"])
        reached = any(
            evaluate_jir_prediction(row["target_jir"], candidate.jir).content_match
            for candidate in candidates.candidates
        )
        reachability.append(reached)
    holdout_boundary = load_boundary_manifest(resolve("structural-selector-holdout-v1").resolved_boundary())
    template_counts = {
        name: Counter(row["metadata"]["mechanical_checks"]["template_fingerprint"] for row in rows)
        for name, rows in loaded.items()
    }
    max_template = max((max(counts.values(), default=0) for counts in template_counts.values()), default=0)
    counts = {name: len(rows) for name, rows in loaded.items()}
    operations = Counter(row["metadata"]["mechanical_checks"]["operation"] for row in all_rows)
    status = (
        all(reachability)
        and all(value == 0 for value in overlaps.values())
        and max_template <= max(2, math.ceil(max(counts.values()) * 0.1))
        and holdout_boundary.record_count == resolve("structural-selector-holdout-v1").record_count
    )
    return {
        "status": "pass" if status else "fail",
        "non_holdout_counts": counts,
        "operations": dict(operations),
        "reachable": sum(reachability),
        "reachable_total": len(reachability),
        "overlap_counts": overlaps,
        "max_template_fingerprint_count": max_template,
        "holdout_rows_authenticated_without_open": holdout_boundary.record_count,
    }


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    raise SystemExit(0 if result["status"] == "pass" else 1)
