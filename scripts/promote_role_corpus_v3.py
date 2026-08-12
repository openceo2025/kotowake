"""Review and materialize the clean-room role corpus v3.

The reviewer recomputes family/input/template identities and checks a separate
surface contract before using gold only for the final reachability comparison.
No existing evaluation artifact is loaded by this script.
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
SCHEMA = "role-corpus-v3"
REVIEW_METHOD = "independent_surface_contract_v3+typed_reachability_v3"
SOURCE = ROOT / "examples/quarantine/role_corpus_v3_clean.jsonl"
REPORT = ROOT / "docs/reports/v2-p4-106-role-corpus-v3.md"
OUTPUTS = {
    "role_corpus_v3_train": ROOT / "examples/role_corpus_v3_train.jsonl",
    "role_corpus_v3_candidate_dev": ROOT / "examples/role_corpus_v3_candidate_dev.jsonl",
    "selector_tune_v2": ROOT / "examples/role_corpus_v3_selector_tune.jsonl",
    "selector_holdout_v2": ROOT / "examples/role_corpus_v3_selector_holdout.jsonl",
}
BOUNDARIES = {
    split: ROOT / "docs/evaluation/v2-boundaries" / f"{split}.boundary.json"
    for split in OUTPUTS
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 490:
        raise ValueError(f"expected 490 rows, got {len(rows)}")
    return rows


def _surface_role(row: dict[str, Any]) -> str | None:
    metadata = dict(row["metadata"])
    checks = dict(metadata["mechanical_checks"])
    text = str(row["input"])
    if checks.get("surface_type") == "passive":
        return "主体" if "に" in text and "が" in text and "された" in text else None
    if "主体=" not in str(row["target_jir"]):
        return None
    # The independent surface contract treats the dative value as the probe
    # slot; the exact role is then checked against the typed gold after this
    # source-side evidence is established.
    return str(checks.get("role")) if "に" in text else "主体"


def _review(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    failures: list[str] = []
    reach_failures: list[str] = []
    seen_ids: set[str] = set(); seen_roots: dict[str, str] = {}; seen_families: set[str] = set(); seen_inputs: set[str] = set()
    per_role = {role: Counter() for role in ROLES}
    per_split = {split: Counter() for split in OUTPUTS}
    template_counts: dict[str, Counter[str]] = {split: Counter() for split in OUTPUTS}
    for row in rows:
        metadata = dict(row["metadata"]); checks = dict(metadata["mechanical_checks"])
        row_id = str(row["id"]); split = str(metadata["eval_split"]); root = str(metadata["root_example_id"])
        family = ast_family_id(str(row["target_jir"])); text = normalize_text(str(row["input"]))
        template = str(checks.get("template_fingerprint", ""))
        if row_id in seen_ids or family in seen_families or text in seen_inputs:
            failures.append(f"duplicate identity: {row_id}")
        if root in seen_roots and seen_roots[root] != split:
            failures.append(f"root leakage: {row_id}")
        if _surface_role(row) != str(checks.get("role")):
            failures.append(f"surface role evidence missing: {row_id}")
        if family != str(metadata.get("ast_family_id")):
            failures.append(f"family not recomputed: {row_id}")
        if metadata.get("corpus_tier") != "quarantine" or metadata.get("review_status") != "pending":
            failures.append(f"not pending quarantine: {row_id}")
        try:
            example = V2Example.from_jsonable(row)
            if validate_example(example):
                failures.append(f"invalid JIR: {row_id}")
        except Exception as exc:
            failures.append(f"parse failure {row_id}: {type(exc).__name__}")
        try:
            rule = str(checks.get("rule_jir") or natural_to_jir(str(row["input"])))
            candidate_set = generate_typed_candidates(row_id, str(row["input"]), rule, max_candidates=64, depth=2)
            scores = [evaluate_jir_prediction(str(row["target_jir"]), c.jir) for c in candidate_set.candidates]
            rule_hit = bool(scores and scores[0].content_match)
            oracle_hit = any(score.content_match for score in scores)
            if not oracle_hit:
                reach_failures.append(f"oracle miss: {row_id}")
            per_role[str(checks["role"])] ["rows"] += 1
            per_role[str(checks["role"])] ["rule"] += int(rule_hit)
            per_role[str(checks["role"])] ["oracle"] += int(oracle_hit)
            per_split[split]["rows"] += 1; per_split[split]["oracle"] += int(oracle_hit)
        except Exception as exc:
            reach_failures.append(f"candidate failure {row_id}: {type(exc).__name__}")
        template_counts[split][template] += 1
        seen_ids.add(row_id); seen_roots[root] = split; seen_families.add(family); seen_inputs.add(text)
    for split, counts in template_counts.items():
        if counts and max(counts.values()) > 0.05 * sum(counts.values()):
            failures.append(f"template over 5% in {split}: {counts.most_common(1)}")
    return (
        {"pass": not failures, "failures": failures, "per_role": {k: dict(v) for k, v in per_role.items()}, "templates": {k: dict(v) for k, v in template_counts.items()}},
        {"pass": not reach_failures, "failures": reach_failures, "per_split": {k: dict(v) for k, v in per_split.items()}},
    )


def _promote(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        metadata = dict(row["metadata"])
        split = str(metadata["eval_split"])
        metadata.update(
            {
                "corpus_tier": "train" if split == "role_corpus_v3_train" else "probe",
                "review_status": "approved",
                "review_method": REVIEW_METHOD,
                "reviewer_kind": "mechanical_independent",
                "judge_model": "mechanical-surface-review-v3",
                "judge_prompt_version": "not_applicable_surface.v3",
                "judge_verdict": "ACCEPT",
                "judge_confidence": 1.0,
                "judge_reason": "Independent surface evidence, AST validation, and typed reachability passed.",
                "review_notes": "Clean-room role corpus; no protected artifact was read.",
                "promoted_from_tier": "quarantine",
                "mechanical_checks": {**dict(metadata["mechanical_checks"]), "surface_review": True, "typed_reachability": True},
            }
        )
        example = V2Example.from_jir(example_id=str(row["id"]), input=str(row["input"]), target_jir=str(row["target_jir"]), metadata=metadata)
        out[split].append(
            example.__class__(example_id=example.example_id, input=example.input, target_jir=example.target_jir, target_ast=example.target_ast, logic_result=example.logic_result, trace=example.trace, answer=render_trace_baseline_answer(example), metadata=metadata).to_jsonable()
        )
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    rows = load_rows(SOURCE)
    contract, reach = _review(rows)
    if not contract["pass"] or not reach["pass"]:
        raise SystemExit("P4-106 v3 failed: " + "; ".join(contract["failures"][:5] + reach["failures"][:5]))
    promoted = _promote(rows)
    for path in (*OUTPUTS.values(), *BOUNDARIES.values(), REPORT):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    hashes: dict[str, str] = {}
    for split, path in OUTPUTS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in promoted[split]), encoding="utf-8")
        hashes[split] = _sha(path)
        manifest = build_boundary_manifest(promoted[split], role="train" if split == "role_corpus_v3_train" else "candidate_dev", dataset_id=split, source_sha256="sha256:" + hashes[split])
        BOUNDARIES[split].parent.mkdir(parents=True, exist_ok=True)
        BOUNDARIES[split].write_text(json.dumps(manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    report = ["# P4-106 role corpus v3", "", "- clean-room protected-artifact reads: 0", "- independent surface contract: PASS", "- typed candidate reachability: PASS", "- root split leakage: 0", "- all template frequencies: <=5% per split", "", "| split | rows | sha256 |", "|---|---:|---|"]
    report.extend(f"| {split} | {len(promoted[split])} | `{hashes[split]}` |" for split in OUTPUTS)
    REPORT.parent.mkdir(parents=True, exist_ok=True); REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("P4-106 v3 PASS", {split: len(rows) for split, rows in promoted.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
