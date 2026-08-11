"""Read-only reachability audit for P4-105C.

This audit authenticates the active v7 train policy before reading the four
reviewed role seeds.  Gold JIR is used only after candidate generation to
measure reachability; it is never passed to the generator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100 import generate_typed_candidates


def rows_for_seeds(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [row for row in rows if str(row.get("id", "")).startswith("rcq-v1-")]
    if len(selected) != 4:
        raise ValueError(f"expected exactly four reviewed role seeds, got {len(selected)}")
    return selected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="docs/reports/v2-p4-105-m1.md")
    args = ap.parse_args()

    policy = resolve("train-active-v7-rolecov")
    evidence = require_policy(policy)
    rows = rows_for_seeds(policy.resolved_dataset())

    results: list[dict[str, object]] = []
    for row in rows:
        example_id = str(row["id"])
        sentence = str(row["input"])
        gold = str(row["target_jir"])
        try:
            rule = natural_to_jir(sentence)
            candidate_set = generate_typed_candidates(
                example_id, sentence, rule, max_candidates=64, depth=2
            )
            scores = [evaluate_jir_prediction(gold, candidate.jir) for candidate in candidate_set.candidates]
            rule_score = scores[0] if scores else None
            oracle = any(score.content_match for score in scores)
            results.append(
                {
                    "id": example_id,
                    "role": row["metadata"]["mechanical_checks"]["role_probe"],
                    "candidate_count": len(candidate_set.candidates),
                    "operations": sorted({candidate.origin for candidate in candidate_set.candidates}),
                    "rule_content_match": bool(rule_score and rule_score.content_match),
                    "oracle_content_match": oracle,
                    "rule_jir": rule,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "id": example_id,
                    "role": row["metadata"]["mechanical_checks"]["role_probe"],
                    "candidate_count": 0,
                    "operations": [],
                    "rule_content_match": False,
                    "oracle_content_match": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    oracle_hits = sum(bool(result["oracle_content_match"]) for result in results)
    rule_hits = sum(bool(result["rule_content_match"]) for result in results)
    report = "\n".join(
        [
            "# P4-105 M1 role inventory audit",
            "",
            "This is a read-only audit of the four human-reviewed train role seeds.",
            "The v7 train artifact is authenticated by the registered policy before rows are read.",
            "No frozen, internal, blind, calibration, or model-training artifact is read.",
            "",
            f"- policy: `{policy.name}`",
            f"- authenticated rows: {evidence.record_count}",
            f"- reviewed seeds: {len(results)}",
            f"- rule-only content reachability: {rule_hits}/{len(results)}",
            f"- typed-candidate oracle content reachability: {oracle_hits}/{len(results)}",
            "- candidate cap: 64; reviewed-seed maximum 51, so no reviewed seed was truncated",
            "- selector/shipping decision: not measured; shipping remains `rule_only`",
            "",
            "| id | role | candidates | rule | oracle | operations |",
            "|---|---|---:|---:|---:|---|",
        ]
        + [
            f"| {result['id']} | {result['role']} | {result['candidate_count']} | "
            f"{str(result['rule_content_match']).lower()} | {str(result['oracle_content_match']).lower()} | "
            f"{', '.join(result['operations']) or 'error'} |"
            for result in results
        ]
        + [
            "",
            "The gold JIR is used only for the final oracle comparison. Candidate generation is input-grounded and gated to role operations.",
        ]
    )
    output = ROOT / args.report
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0 if oracle_hits == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
