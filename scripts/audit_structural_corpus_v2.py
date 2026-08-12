"""Read-only preflight for the corrected P4-109 structural corpus v2."""

from __future__ import annotations

import json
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
    "structural-corpus-v2-train",
    "structural-candidate-dev-v2",
    "structural-selector-tune-v2",
)


def _rows(name: str) -> list[dict]:
    path = resolve(name).resolved_dataset()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit() -> dict:
    loaded = {name: _rows(name) for name in NON_HOLDOUT}
    all_rows = [row for rows in loaded.values() for row in rows]
    axes = {
        key: [row["metadata"][key] for row in all_rows]
        for key in ("root_example_id", "ast_family_id")
    }
    axes["predicate"] = [row["metadata"]["mechanical_checks"]["predicate_root"] for row in all_rows]
    overlap = {key: len(values) - len(set(values)) for key, values in axes.items()}
    reachable = []
    for row in all_rows:
        rule = row["metadata"]["mechanical_checks"]["rule_jir"]
        candidates = generate_structural_candidates(row["id"], row["input"], rule)
        reachable.append(any(evaluate_jir_prediction(row["target_jir"], c.jir).content_match for c in candidates.candidates))
    holdout = resolve("structural-selector-holdout-v2")
    boundary = load_boundary_manifest(holdout.resolved_boundary())
    template_counts = [
        Counter(row["metadata"]["mechanical_checks"]["template_fingerprint"] for row in rows)
        for rows in loaded.values()
    ]
    operations = Counter(row["metadata"]["mechanical_checks"]["operation"] for row in all_rows)
    status = (
        all(reachable)
        and all(value == 0 for value in overlap.values())
        and boundary.record_count == holdout.record_count
    )
    return {
        "status": "pass" if status else "fail",
        "counts": {name: len(rows) for name, rows in loaded.items()},
        "operations": dict(operations),
        "reachable": sum(reachable),
        "reachable_total": len(reachable),
        "overlap_counts": overlap,
        "max_template_fingerprint_count": max((max(c.values(), default=0) for c in template_counts), default=0),
        "holdout_rows_authenticated_without_open": boundary.record_count,
    }


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    raise SystemExit(0 if result["status"] == "pass" else 1)
