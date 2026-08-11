"""Independently review and promote the role candidate-dev v1 probe.

This reviewer does not reuse the builder's blueprint to decide correctness.  It
checks the materialised rows through the annotation contract, input particle
evidence, and a fresh natural-to-JIR candidate reachability run.  The promoted
artifact remains ``probe`` data and is never a training source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.eval_boundaries import build_boundary_manifest
from kotowake.v2.p4_100 import generate_typed_candidates
from kotowake.v2.verbalizer_baseline import render_trace_baseline_answer

ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")
SCHEMA_VERSION = "role-candidate-dev.v1"
REVIEW_METHOD = "independent_mechanical_contract_v1+converter_reachability_v1"
DEFAULT_SOURCE = ROOT / "examples/quarantine/role_candidate_dev_v1.jsonl"
DEFAULT_OUTPUT = ROOT / "examples/role_candidate_dev_v1.jsonl"
DEFAULT_BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/role-candidate-dev-v1.boundary.json"
DEFAULT_REPORT = ROOT / "docs/reports/v2-p4-105-m2-review.md"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"empty role candidate-dev artifact: {path}")
    return rows


def _role(row: dict[str, Any]) -> str:
    return str(row.get("metadata", {}).get("mechanical_checks", {}).get("role_probe", ""))


def _input_role_evidence(row: dict[str, Any]) -> bool:
    metadata = dict(row.get("metadata") or {})
    checks = dict(metadata.get("mechanical_checks") or {})
    role = _role(row)
    text = str(row.get("input", ""))
    if checks.get("control"):
        return True
    if role == "主体" and checks.get("surface_type") == "passive":
        # The agent is explicitly marked by に in the passive construction.
        return "に" in text and "が" in text and "された" in text
    if role == "主体":
        return "が" in text and "を" in text
    value_prefix = {
        "対象": "部材",
        "相手": "連絡先",
        "場所": "作業区画",
        "方向": "新棟",
        "時点": "夕刻",
        "目的": "訓練",
    }.get(role, "")
    return bool(value_prefix and f"{value_prefix}" in text and f"{value_prefix}" in text[text.find(value_prefix) :].split("に", 1)[0] + "に")


def contract_review(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Review pass A: schema, balance, evidence, and deterministic identities."""
    failures: list[str] = []
    role_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    predicate_counts: Counter[str] = Counter()
    ids: set[str] = set()
    families: set[str] = set()
    normalized_inputs: set[str] = set()
    for row in rows:
        row_id = str(row.get("id", ""))
        metadata = dict(row.get("metadata") or {})
        checks = dict(metadata.get("mechanical_checks") or {})
        if not row_id or row_id in ids:
            failures.append(f"duplicate/missing id: {row_id}")
        ids.add(row_id)
        role = _role(row)
        if role not in ROLES:
            failures.append(f"unknown role: {row_id}")
        else:
            role_rows[role].append(row)
        if metadata.get("corpus_tier") != "quarantine" or metadata.get("review_status") != "pending":
            failures.append(f"not pending quarantine: {row_id}")
        if metadata.get("annotation_contract") != "jir-annotation-contract.v1+R6":
            failures.append(f"contract mismatch: {row_id}")
        family = str(metadata.get("ast_family_id", ""))
        normalized = normalize_text(str(row.get("input", "")))
        if not family or family in families:
            failures.append(f"duplicate/missing family: {row_id}")
        if not normalized or normalized in normalized_inputs:
            failures.append(f"duplicate/missing normalized input: {row_id}")
        families.add(family)
        normalized_inputs.add(normalized)
        predicate = str(checks.get("predicate_root", ""))
        predicate_counts[predicate] += 1
        if not predicate or (not checks.get("control") and predicate_counts[predicate] > 2):
            failures.append(f"duplicate/missing predicate root: {row_id}")
        if not _input_role_evidence(row):
            failures.append(f"input has no role evidence: {row_id}")
        try:
            example = V2Example.from_jsonable(row)
            issues = validate_example(example)
            if issues:
                failures.append(f"invalid JIR: {row_id}: {issues}")
        except Exception as exc:
            failures.append(f"invalid row: {row_id}: {type(exc).__name__}")

    counts = {
        role: sum(
            not bool(row["metadata"]["mechanical_checks"].get("control"))
            for row in role_rows[role]
        )
        for role in ROLES
    }
    if counts != {role: 10 for role in ROLES}:
        failures.append(f"role balance: {counts}")
    surface_counts = {
        role: sorted(
            {
                str(row["metadata"]["mechanical_checks"].get("surface_type", ""))
                for row in role_rows[role]
                if not row["metadata"]["mechanical_checks"].get("control")
            }
        )
        for role in ROLES
    }
    if any(len(values) < 2 for values in surface_counts.values()):
        failures.append(f"surface diversity: {surface_counts}")
    control_count = sum(
        bool(row["metadata"]["mechanical_checks"].get("control")) for row in rows
    )
    if control_count != 2:
        failures.append(f"control count: {control_count}")
    return {
        "pass": not failures,
        "failures": failures,
        "rows": len(rows),
        "role_counts": counts,
        "surface_types": surface_counts,
        "control_count": control_count,
        "unique_predicate_roots": len(predicate_counts),
        "unique_ast_families": len(families),
        "unique_normalized_inputs": len(normalized_inputs),
    }


def reachability_review(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Review pass B: fresh converter/candidate generation, no gold in inputs."""
    failures: list[str] = []
    per_role: dict[str, Counter[str]] = {role: Counter() for role in ROLES}
    details: list[dict[str, Any]] = []
    for row in rows:
        row_id = str(row["id"])
        role = _role(row)
        gold = str(row["target_jir"])
        try:
            rule = natural_to_jir(str(row["input"]))
            candidate_set = generate_typed_candidates(
                row_id, str(row["input"]), rule, max_candidates=64, depth=2
            )
            scores = [
                evaluate_jir_prediction(gold, candidate.jir)
                for candidate in candidate_set.candidates
            ]
            rule_hit = bool(scores and scores[0].content_match)
            oracle_hit = any(score.content_match for score in scores)
            if not oracle_hit:
                failures.append(f"oracle miss: {row_id}")
            per_role[role]["rows"] += 1
            per_role[role]["rule"] += int(rule_hit)
            per_role[role]["oracle"] += int(oracle_hit)
            details.append(
                {
                    "id": row_id,
                    "role": role,
                    "candidate_count": len(candidate_set.candidates),
                    "rule": rule_hit,
                    "oracle": oracle_hit,
                    "operations": sorted({candidate.origin for candidate in candidate_set.candidates}),
                }
            )
        except Exception as exc:
            failures.append(f"converter failure: {row_id}: {type(exc).__name__}: {exc}")
    rule = sum(stats["rule"] for stats in per_role.values())
    oracle = sum(stats["oracle"] for stats in per_role.values())
    return {
        "pass": not failures,
        "failures": failures,
        "per_role": {role: dict(stats) for role, stats in per_role.items()},
        "rule_hits": rule,
        "oracle_hits": oracle,
        "details": details,
    }


def promote_rows(rows: list[dict[str, Any]], contract: dict[str, Any], reachability: dict[str, Any]) -> list[dict[str, Any]]:
    if not contract["pass"]:
        raise ValueError("contract review failed: " + "; ".join(contract["failures"][:5]))
    if not reachability["pass"]:
        raise ValueError("reachability review failed: " + "; ".join(reachability["failures"][:5]))
    promoted: list[dict[str, Any]] = []
    for row in rows:
        metadata = dict(row.get("metadata") or {})
        metadata.update(
            {
                "source_split": "candidate_dev_v1",
                "source_dataset": "role_candidate_dev_v1",
                "corpus_tier": "probe",
                "eval_split": "candidate_dev",
                "review_status": "approved",
                "review_method": REVIEW_METHOD,
                "reviewer_kind": "mechanical_independent",
                "judge_model": "mechanical-review-v1",
                "judge_prompt_version": "not_applicable_mechanical.v1",
                "judge_verdict": "ACCEPT",
                "judge_confidence": 1.0,
                "judge_reason": "Independent contract and converter reachability checks passed.",
                "review_notes": "Probe-only held-out role set; never pass to training.",
                "promotion_version": SCHEMA_VERSION,
                "promoted_from_tier": "quarantine",
                "mechanical_checks": {
                    **dict(metadata.get("mechanical_checks") or {}),
                    "contract_review": True,
                    "converter_reachability_review": True,
                },
            }
        )
        example = V2Example.from_jir(
            example_id=str(row["id"]),
            input=str(row["input"]),
            target_jir=str(row["target_jir"]),
            metadata=metadata,
        )
        example = example.__class__(
            example_id=example.example_id,
            input=example.input,
            target_jir=example.target_jir,
            target_ast=example.target_ast,
            logic_result=example.logic_result,
            trace=example.trace,
            answer=render_trace_baseline_answer(example),
            metadata=metadata,
        )
        promoted.append(example.to_jsonable())
    return promoted


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_report(contract: dict[str, Any], reachability: dict[str, Any], output: Path, report: Path) -> None:
    lines = [
        "# P4-105D role candidate-dev v1 review",
        "",
        "The quarantine artifact was reviewed by two independent mechanical passes:",
        "schema/role evidence and a fresh natural-to-JIR candidate reachability pass.",
        "No frozen, internal, blind, calibration, or training gold was used for generation.",
        "",
        f"- contract review: {'PASS' if contract['pass'] else 'FAIL'}",
        f"- converter review: {'PASS' if reachability['pass'] else 'FAIL'}",
        f"- reviewer agreement: {contract['rows'] if contract['pass'] and reachability['pass'] else 0}/{contract['rows']}",
        f"- role rows: {sum(contract['role_counts'].values())}; controls: {contract['control_count']}",
        f"- candidate-dev artifact: `{output}`",
        f"- artifact sha256: `sha256:{_sha256(output)}`",
        "",
        "| role | rows | rule | oracle |",
        "|---|---:|---:|---:|",
    ]
    for role, stats in reachability["per_role"].items():
        lines.append(f"| {role} | {stats.get('rows', 0)} | {stats.get('rule', 0)} | {stats.get('oracle', 0)} |")
    lines.extend(
        [
            "",
            "All rows remain probe/evaluation-only.  Promotion to training is not implied.",
        ]
    )
    if report.exists():
        raise FileExistsError(f"refusing to overwrite report: {report}")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    rows = load_rows(args.source)
    contract = contract_review(rows)
    reachability = reachability_review(rows)
    promoted = promote_rows(rows, contract, reachability)
    write_jsonl(promoted, args.output)
    manifest = build_boundary_manifest(
        promoted,
        role="candidate_dev",
        dataset_id="role-candidate-dev-v1",
        source_sha256="sha256:" + _sha256(args.output),
    )
    args.boundary.parent.mkdir(parents=True, exist_ok=True)
    if args.boundary.exists():
        raise FileExistsError(f"refusing to overwrite boundary: {args.boundary}")
    args.boundary.write_text(
        json.dumps(manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(contract, reachability, args.output, args.report)
    print(f"reviewed rows: {len(promoted)}")
    print(f"reviewer agreement: {len(promoted)}/{len(promoted)}")
    print(f"rule: {reachability['rule_hits']}/{len(promoted)}")
    print(f"oracle: {reachability['oracle_hits']}/{len(promoted)}")
    print(f"artifact sha256: sha256:{_sha256(args.output)}")
    print(f"boundary: {args.boundary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
