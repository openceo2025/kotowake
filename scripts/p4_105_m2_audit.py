"""P4-105E role oracle gate and safety audit.

The candidate-dev policy is authenticated before its rows are loaded.  Gold is
consulted only after deterministic natural-to-JIR and typed-candidate
generation, and no model or training artifact is touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.jir.ast import AstDocument
from kotowake.jir.parser import parse_document
from kotowake.jir.validator import ERROR, validate
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.dataset_roles import require_policy, require_row_contract
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100 import generate_typed_candidates

ROLE_POLICY = "role-candidate-dev-v1"
DEV_PATH = ROOT / "examples/v2_dev_v4.jsonl"
REPORT = ROOT / "docs/reports/v2-p4-105-m2.md"
MAX_CANDIDATES = 64


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _predicate_set(doc: AstDocument) -> set[str]:
    values: set[str] = set()
    for fact in doc.facts:
        values.add(fact.literal.atom.predicate)
    for rule in doc.rules:
        values.update(condition.atom.predicate for condition in rule.conditions)
        values.add(rule.conclusion.atom.predicate)
    values.update(query.atom.predicate for query in doc.queries)
    return values


def _role_bindings(doc: AstDocument) -> set[tuple[str, str, str]]:
    values: set[tuple[str, str, str]] = set()
    atoms = [fact.literal.atom for fact in doc.facts]
    atoms += [rule.conclusion.atom for rule in doc.rules]
    atoms += [query.atom for query in doc.queries]
    for atom in atoms:
        values.update((atom.predicate, role, value) for role, value in atom.roles)
    return values


def _unreachable_class(rule: str, gold: str, candidate_count: int) -> str:
    if not rule.strip():
        return "parse"
    if candidate_count >= MAX_CANDIDATES:
        return "cap_truncation"
    try:
        rule_doc = AstDocument.from_jir_text(rule)
        gold_doc = AstDocument.from_jir_text(gold)
    except Exception:
        return "parse"
    if _predicate_set(rule_doc) != _predicate_set(gold_doc):
        return "predicate"
    if {atom.predicate for atom in rule_doc.facts[0:]} != {atom.predicate for atom in gold_doc.facts[0:]}:
        return "structure"
    if _role_bindings(rule_doc) != _role_bindings(gold_doc):
        return "role"
    return "structure"


def measure(rows: list[dict[str, Any]], *, label: str) -> dict[str, Any]:
    per_role: dict[str, Counter[str]] = defaultdict(Counter)
    unreachable: Counter[str] = Counter()
    parse_ok = validate_ok = grounded_ok = 0
    rule_first_preserved = 0
    details: list[dict[str, Any]] = []
    for row in rows:
        role = str(row.get("metadata", {}).get("mechanical_checks", {}).get("role_probe", "unknown"))
        gold = str(row.get("target_jir", ""))
        sentence = str(row.get("input", ""))
        try:
            rule = natural_to_jir(sentence)
            rule_doc = AstDocument.from_jir_text(rule)
            parse_ok += 1
            validation = validate(parse_document(rule))
            if not any(issue.level == ERROR for issue in validation):
                validate_ok += 1
            candidate_set = generate_typed_candidates(
                str(row.get("id", "")), sentence, rule,
                max_candidates=MAX_CANDIDATES, depth=2,
            )
            if candidate_set.candidates and candidate_set.candidates[0].jir == rule:
                rule_first_preserved += 1
            # typed_candidates only admits parse/validator-clean candidates;
            # keep this explicit as a trace-grounding proxy for the gate.
            for candidate in candidate_set.candidates:
                candidate_example = V2Example.from_jir(
                    example_id=str(row.get("id", "candidate")),
                    input=sentence,
                    target_jir=candidate.jir,
                )
                if not validate_example(candidate_example):
                    grounded_ok += 1
            scores = [evaluate_jir_prediction(gold, c.jir) for c in candidate_set.candidates]
            rule_hit = bool(scores and scores[0].content_match)
            oracle_hit = any(score.content_match for score in scores)
            per_role[role]["rows"] += 1
            per_role[role]["rule"] += int(rule_hit)
            per_role[role]["oracle"] += int(oracle_hit)
            if not oracle_hit:
                category = _unreachable_class(rule, gold, len(candidate_set.candidates))
                unreachable[category] += 1
            details.append(
                {
                    "id": str(row.get("id", "")),
                    "role": role,
                    "candidate_count": len(candidate_set.candidates),
                    "rule": rule_hit,
                    "oracle": oracle_hit,
                    "control": bool(row.get("metadata", {}).get("mechanical_checks", {}).get("control")),
                }
            )
        except Exception as exc:
            unreachable["parse"] += 1
            per_role[role]["rows"] += 1
            details.append(
                {
                    "id": str(row.get("id", "")),
                    "role": role,
                    "candidate_count": 0,
                    "rule": False,
                    "oracle": False,
                    "control": bool(row.get("metadata", {}).get("mechanical_checks", {}).get("control")),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    rule_hits = sum(item["rule"] for item in per_role.values())
    oracle_hits = sum(item["oracle"] for item in per_role.values())
    return {
        "label": label,
        "rows": len(rows),
        "rule_hits": rule_hits,
        "oracle_hits": oracle_hits,
        "rule_rate": rule_hits / len(rows) if rows else 0.0,
        "oracle_rate": oracle_hits / len(rows) if rows else 0.0,
        "net_gain": oracle_hits - rule_hits,
        "per_role": {key: dict(value) for key, value in sorted(per_role.items())},
        "unreachable": dict(sorted(unreachable.items())),
        "parse_ok": parse_ok,
        "validate_ok": validate_ok,
        "grounded_candidates": grounded_ok,
        "rule_first_preserved": rule_first_preserved,
        "role_rows": sum(not bool(item.get("control")) for item in details),
        "control_rows": sum(bool(item.get("control")) for item in details),
        "control_oracle_hits": sum(bool(item.get("control")) and bool(item.get("oracle")) for item in details),
        "details": details,
    }


def write_report(role_evidence: Any, probe: dict[str, Any], dev: dict[str, Any], *, output: Path) -> None:
    improved_roles = [
        role
        for role, stats in probe["per_role"].items()
        if stats.get("oracle", 0) > stats.get("rule", 0)
    ]
    role_probe_rows = probe["role_rows"]
    gate_pass = (
        role_probe_rows == 70
        and probe["oracle_hits"] == probe["rows"]
        and len(improved_roles) >= 4
        and probe["oracle_hits"] > probe["rule_hits"]
        and not probe["unreachable"]
        and probe["rule_first_preserved"] == probe["rows"]
        and dev["oracle_hits"] >= dev["rule_hits"]
    )
    lines = [
        "# P4-105E role oracle gate",
        "",
        "The role candidate-dev artifact was authenticated by its pinned policy before rows were read.",
        "Generation used only the natural input and the deterministic converter; gold was used only for scoring.",
        "",
        f"- policy: `{ROLE_POLICY}`",
        f"- authenticated rows: {role_evidence.record_count}",
        f"- candidate-dev: rule {probe['rule_hits']}/{probe['rows']} ({probe['rule_rate']:.1%}), oracle {probe['oracle_hits']}/{probe['rows']} ({probe['oracle_rate']:.1%}), net +{probe['net_gain']}",
        f"- controlled role rows: {probe['oracle_hits'] - probe['control_oracle_hits']}/{role_probe_rows} oracle; controls {probe['control_oracle_hits']}/{probe['control_rows']}",
        f"- roles with oracle > rule: {', '.join(improved_roles) or 'none'} ({len(improved_roles)})",
        f"- unreachable classification: {probe['unreachable'] or 'none'}",
        f"- rule-first preserved: {probe['rule_first_preserved']}/{probe['rows']}",
        "",
        "| role | rows | rule | oracle |",
        "|---|---:|---:|---:|",
    ]
    for role, stats in probe["per_role"].items():
        lines.append(f"| {role} | {stats.get('rows', 0)} | {stats.get('rule', 0)} | {stats.get('oracle', 0)} |")
    lines.extend(
        [
            "",
            f"- existing dev_v4: rule {dev['rule_hits']}/{dev['rows']} ({dev['rule_rate']:.1%}), oracle {dev['oracle_hits']}/{dev['rows']} ({dev['oracle_rate']:.1%}), net +{dev['net_gain']}",
            f"- dev_v4 parse/validate/grounded: {dev['parse_ok']}/{dev['validate_ok']}/{dev['grounded_candidates']}",
            f"- candidate-dev parse/validate/grounded: {probe['parse_ok']}/{probe['validate_ok']}/{probe['grounded_candidates']}",
            f"- M2 gate: **{'PASS' if gate_pass else 'FAIL'}**",
            "- shipping configuration remains `rule_only`; no selector or training change is authorised by this gate.",
        ]
    )
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not gate_pass:
        raise RuntimeError("P4-105E gate failed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    policy = resolve(ROLE_POLICY)
    evidence = require_policy(policy)
    path = policy.resolved_dataset()
    require_row_contract(path, corpus_tier="probe", eval_split="candidate_dev", review_status="approved")
    probe = measure(load_rows(path), label="candidate-dev-v1")
    dev = measure(load_rows(DEV_PATH), label="dev_v4")
    write_report(evidence, probe, dev, output=args.report)
    print(f"candidate-dev rule/oracle: {probe['rule_hits']}/{probe['rows']} -> {probe['oracle_hits']}/{probe['rows']}")
    print(f"dev_v4 rule/oracle: {dev['rule_hits']}/{dev['rows']} -> {dev['oracle_hits']}/{dev['rows']}")
    print(f"unreachable: {probe['unreachable'] or 'none'}")
    print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
