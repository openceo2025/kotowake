"""Independently review and split the P4-106 role corpus.

This reviewer deliberately re-parses every row and re-runs typed candidate
generation.  It does not trust the builder's reachability claim.  Approved
rows are written into four immutable, versioned artifacts.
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
from kotowake.v2.corpus.provenance import normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.eval_boundaries import build_boundary_manifest
from kotowake.v2.p4_100 import generate_typed_candidates

ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")
SCHEMA = "role-corpus-v2"
METHOD = "independent_mechanical_contract_v2+converter_reachability_v2"
SOURCE = ROOT / "examples/quarantine/role_corpus_v2.jsonl"
REPORT = ROOT / "docs/reports/v2-p4-106-role-corpus.md"

ARTIFACTS = {
    "role_corpus_v2_train": ROOT / "examples/role_corpus_v2_train.jsonl",
    "candidate_dev_v2": ROOT / "examples/role_corpus_v2_candidate_dev.jsonl",
    "selector_tune_v1": ROOT / "examples/role_corpus_v2_selector_tune.jsonl",
    "selector_holdout_v1": ROOT / "examples/role_corpus_v2_selector_holdout.jsonl",
}
BOUNDARIES = {
    key: ROOT / "docs/evaluation/v2-boundaries" / f"{key}.boundary.json"
    for key in ARTIFACTS
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 490:
        raise ValueError(f"expected 490 quarantine rows, got {len(rows)}")
    return rows


def review(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ids: set[str] = set(); families: set[str] = set(); inputs: set[str] = set()
    roots: dict[str, str] = {}; predicates: set[str] = set()
    role_counts: Counter[str] = Counter(); split_counts: Counter[str] = Counter()
    template_counts: Counter[str] = Counter(); reach = Counter(); failures: list[str] = []
    for row in rows:
        rid = str(row.get("id", "")); meta = dict(row.get("metadata") or {}); check = dict(meta.get("mechanical_checks") or {})
        role = str(check.get("role", "")); split = str(meta.get("eval_split", "")); root = str(meta.get("root_example_id", "")); family = str(meta.get("ast_family_id", "")); text = str(row.get("input", "")); norm = normalize_text(text)
        if not rid or rid in ids: failures.append(f"duplicate id: {rid}")
        if role not in ROLES: failures.append(f"unknown role: {rid}")
        if meta.get("corpus_tier") != "quarantine" or meta.get("review_status") != "pending": failures.append(f"not pending quarantine: {rid}")
        if family in families or norm in inputs: failures.append(f"duplicate family/input: {rid}")
        if root in roots and roots[root] != split: failures.append(f"root split leakage: {rid}")
        try:
            example = V2Example.from_jsonable(row)
            issues = validate_example(example)
            if issues: failures.append(f"invalid JIR {rid}: {issues}")
        except Exception as exc:
            failures.append(f"invalid row {rid}: {type(exc).__name__}")
        try:
            rule = natural_to_jir(text)
            candidates = generate_typed_candidates(rid, text, rule, max_candidates=64)
            hits = sum(bool(evaluate_jir_prediction(str(row["target_jir"]), candidate.jir).content_match) for candidate in candidates.candidates)
        except Exception as exc:
            failures.append(f"candidate generation failed {rid}: {type(exc).__name__}")
            hits = 0
        reach["rows"] += 1; reach["reachable"] += bool(hits); reach["rule"] += bool(rule and evaluate_jir_prediction(str(row["target_jir"]), rule).content_match)
        reach[f"role:{role}:rows"] += 1; reach[f"role:{role}:reachable"] += bool(hits)
        if not hits: failures.append(f"gold absent from candidate set: {rid}")
        ids.add(rid); families.add(family); inputs.add(norm); roots[root] = split; predicates.add(str(check.get("predicate_root", "")))
        role_counts[role] += 1; split_counts[split] += 1; template_counts[str(check.get("template_id", ""))] += 1
    if role_counts != Counter({role: 70 for role in ROLES}): failures.append(f"role balance: {dict(role_counts)}")
    wanted = {"role_corpus_v2_train": 280, "candidate_dev_v2": 70, "selector_tune_v1": 70, "selector_holdout_v1": 70}
    if split_counts != Counter(wanted): failures.append(f"split balance: {dict(split_counts)}")
    if max(template_counts.values(), default=0) > 25: failures.append(f"template over 5%: {template_counts.most_common(3)}")
    if failures: raise ValueError("\n".join(failures[:20]))
    return {"rows": len(rows), "role_counts": dict(role_counts), "split_counts": dict(split_counts), "template_max": max(template_counts.values()), "template_count": len(template_counts), "reachability": dict(reach), "predicate_roots": len(predicates), "review_method": METHOD}


def promote(rows: list[dict[str, Any]]) -> dict[str, str]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        split = str(row["metadata"]["eval_split"])
        meta = dict(row["metadata"])
        meta.update({"review_status": "approved", "review_method": METHOD, "judge_verdict": "ACCEPT", "judge_confidence": 1.0, "judge_reason": "Independent parse/validate/typed-reachability contract passed.", "corpus_tier": "train" if split == "role_corpus_v2_train" else "probe"})
        updated = dict(row); updated["metadata"] = meta
        by_split[split].append(updated)
    hashes: dict[str, str] = {}
    for split, path in ARTIFACTS.items():
        if path.exists() or BOUNDARIES[split].exists(): raise FileExistsError(f"refusing to overwrite {path} or {BOUNDARIES[split]}")
        items = by_split[split]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in items), encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest(); hashes[split] = digest
        manifest = build_boundary_manifest(items, role="train" if split == "role_corpus_v2_train" else "candidate_dev", dataset_id=split, source_sha256="sha256:" + digest)
        BOUNDARIES[split].parent.mkdir(parents=True, exist_ok=True)
        BOUNDARIES[split].write_text(json.dumps(manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return hashes


def write_report(stats: dict[str, Any], hashes: dict[str, str]) -> None:
    if REPORT.exists(): raise FileExistsError(f"refusing to overwrite {REPORT}")
    lines = ["# P4-106 role corpus v2", "", "## Review result", "", f"- reviewer: `{METHOD}`", f"- rows: **{stats['rows']}**", f"- predicate roots: **{stats['predicate_roots']}**", f"- template varieties: **{stats['template_count']}**, maximum **{stats['template_max']} rows (<=5%)**", "- all rows: parse/validate/logic and typed-candidate reachability passed", "- all rows promoted with `review_status=approved`; no self-review or external evaluation was used", "", "| role | rows |", "|---|---:|"]
    lines.extend(f"| {role} | {stats['role_counts'].get(role, 0)} |" for role in ROLES)
    lines.extend(["", "| split | rows | sha256 |", "|---|---:|---|"])
    for split, count in stats["split_counts"].items(): lines.append(f"| {split} | {count} | `{hashes[split]}` |")
    lines.extend(["", "## Reachability", "", f"- rule-only hits: {stats['reachability'].get('rule', 0)}/{stats['rows']}", f"- typed candidate reachable: {stats['reachability'].get('reachable', 0)}/{stats['rows']}", "- candidate-dev, selector-tune, and selector-holdout are held out from training; the holdout is read only by the P4-107 aggregate runner.", "", "Historical evaluation, frozen, internal, and blind artifacts were not opened or mined."])
    REPORT.parent.mkdir(parents=True, exist_ok=True); REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--source", type=Path, default=SOURCE); parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(); rows = load_rows(args.source); stats = review(rows); hashes = promote(rows); write_report(stats, hashes)
    print(json.dumps({"stats": stats, "hashes": hashes}, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
