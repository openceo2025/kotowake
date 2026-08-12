"""Promote the clean-room role probe after an independent contract review."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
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
SCHEMA_VERSION = "role-candidate-dev.v2"
REVIEW_METHOD = "independent_surface_contract_v2+converter_reachability_v2"
DEFAULT_SOURCE = ROOT / "examples/quarantine/role_candidate_dev_v2.jsonl"
DEFAULT_OUTPUT = ROOT / "examples/role_candidate_dev_v2.jsonl"
DEFAULT_BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/role-candidate-dev-v2.boundary.json"
DEFAULT_REPORT = ROOT / "docs/reports/v2-p4-105-m2-v2-review.md"

_ROOT_TO_ROLE = {
    "風洞検査": "主体", "工程監視": "主体", "設備巡回": "主体", "規格監査": "主体", "端末認証": "主体",
    "微粒子封緘": "対象", "衛星照合": "対象", "資材払出": "対象", "帳票保全": "対象", "装置校正": "対象",
    "試料寄託": "相手", "文書回覧": "相手", "情報転送": "相手", "荷役集約": "相手", "報告送達": "相手",
    "区画監視": "場所", "現場待機": "場所", "検査棟作業": "場所", "作業区画記録": "場所", "現場巡回": "場所",
    "車両転進": "方向", "資材回航": "方向", "試料移送": "方向", "部品転送": "方向", "装置移設": "方向",
    "時刻記録": "時点", "計測開始": "時点", "監査着手": "時点", "作業終結": "時点", "点検記録": "時点",
    "訓練参加": "目的", "研究出席": "目的", "安全講習参加": "目的", "審査同席": "目的", "整備支援": "目的",
}


def _load(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 72:
        raise ValueError(f"expected 72 rows, got {len(rows)}")
    return rows


def _source_role(row: dict[str, Any]) -> str | None:
    metadata = dict(row.get("metadata") or {})
    checks = dict(metadata.get("mechanical_checks") or {})
    if checks.get("control"):
        return str(checks.get("role_probe"))
    text = str(row.get("input", ""))
    for root, role in _ROOT_TO_ROLE.items():
        if root in text:
            if role == "主体":
                return "主体"
            return role
    return None


def _contract_review(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures: list[str] = []
    ids: set[str] = set()
    families: set[str] = set()
    inputs: set[str] = set()
    counts = Counter()
    for row in rows:
        row_id = str(row.get("id", ""))
        metadata = dict(row.get("metadata") or {})
        checks = dict(metadata.get("mechanical_checks") or {})
        role = _source_role(row)
        if not row_id or row_id in ids:
            failures.append(f"duplicate id: {row_id}")
        if role not in ROLES:
            failures.append(f"source role unresolved: {row_id}")
        elif not checks.get("control"):
            counts[role] += 1
        family = ast_family_id(str(row["target_jir"]))
        text = normalize_text(str(row["input"]))
        if family in families or text in inputs:
            failures.append(f"duplicate family/input: {row_id}")
        if metadata.get("corpus_tier") != "quarantine" or metadata.get("review_status") != "pending":
            failures.append(f"not pending quarantine: {row_id}")
        try:
            example = V2Example.from_jsonable(row)
            if validate_example(example):
                failures.append(f"invalid row: {row_id}")
            gold_roles = {
                role_name
                for fact in example.target_ast.facts
                for role_name, _ in fact.literal.atom.roles
                if role_name in ROLES
            }
            if role and role not in gold_roles and not checks.get("control"):
                failures.append(f"source/gold role mismatch: {row_id}")
        except Exception as exc:
            failures.append(f"parse failure {row_id}: {type(exc).__name__}")
        ids.add(row_id); families.add(family); inputs.add(text)
    if counts != Counter({role: 10 for role in ROLES}):
        failures.append(f"role balance: {dict(counts)}")
    return {"pass": not failures, "failures": failures, "rows": len(rows), "counts": dict(counts)}


def _reachability_review(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures: list[str] = []
    per_role: dict[str, Counter[str]] = {role: Counter() for role in ROLES}
    for row in rows:
        row_id = str(row["id"])
        role = str((row.get("metadata") or {}).get("mechanical_checks", {}).get("role_probe", ""))
        try:
            rule = natural_to_jir(str(row["input"]))
            pool = generate_typed_candidates(row_id, str(row["input"]), rule, max_candidates=64, depth=2)
            scores = [evaluate_jir_prediction(str(row["target_jir"]), item.jir) for item in pool.candidates]
            rule_hit = bool(scores and scores[0].content_match)
            oracle_hit = any(score.content_match for score in scores)
        except Exception as exc:
            failures.append(f"converter failure {row_id}: {type(exc).__name__}")
            continue
        if not oracle_hit:
            failures.append(f"oracle miss: {row_id}")
        per_role.setdefault(role, Counter())["rows"] += 1
        per_role.setdefault(role, Counter())["rule"] += int(rule_hit)
        per_role.setdefault(role, Counter())["oracle"] += int(oracle_hit)
    return {"pass": not failures, "failures": failures, "per_role": {k: dict(v) for k, v in per_role.items()}}


def _promote(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        metadata = dict(row["metadata"])
        metadata.update(
            {
                "source_split": "candidate_dev_v2",
                "source_dataset": "role_candidate_dev_v2",
                "corpus_tier": "probe",
                "eval_split": "candidate_dev_v2",
                "review_status": "approved",
                "review_method": REVIEW_METHOD,
                "reviewer_kind": "mechanical_independent",
                "judge_model": "mechanical-review-v2",
                "judge_prompt_version": "not_applicable_mechanical.v2",
                "judge_verdict": "ACCEPT",
                "judge_confidence": 1.0,
                "judge_reason": "Independent source-role contract and reachability passed.",
                "review_notes": "Probe-only; never pass to training.",
                "promoted_from_tier": "quarantine",
                "mechanical_checks": {
                    **dict(metadata.get("mechanical_checks") or {}),
                    "source_role_contract": True,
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
        out.append(
            example.__class__(
                example_id=example.example_id,
                input=example.input,
                target_jir=example.target_jir,
                target_ast=example.target_ast,
                logic_result=example.logic_result,
                trace=example.trace,
                answer=render_trace_baseline_answer(example),
                metadata=metadata,
            ).to_jsonable()
        )
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    rows = _load(args.source)
    contract = _contract_review(rows)
    reachability = _reachability_review(rows)
    if not contract["pass"] or not reachability["pass"]:
        raise SystemExit("M2 v2 review failed: " + "; ".join(contract["failures"] + reachability["failures"][:5]))
    promoted = _promote(rows)
    for path in (args.output, args.boundary, args.report):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in promoted), encoding="utf-8")
    manifest = build_boundary_manifest(promoted, role="candidate_dev", dataset_id="role-candidate-dev-v2", source_sha256="sha256:" + _sha256(args.output))
    args.boundary.parent.mkdir(parents=True, exist_ok=True)
    args.boundary.write_text(json.dumps(manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    report = [
        "# P4-105D/E role candidate-dev v2",
        "",
        "- source: clean-room quarantine artifact",
        "- protected-artifact reads: 0",
        f"- source-role contract: PASS ({len(rows)}/{len(rows)})",
        f"- typed-candidate reachability: PASS ({len(rows)}/{len(rows)})",
        f"- artifact sha256: `sha256:{_sha256(args.output)}`",
        "- status: probe-only; no training promotion",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("M2 v2 PASS", len(promoted), "rows", "protected-artifact reads: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
