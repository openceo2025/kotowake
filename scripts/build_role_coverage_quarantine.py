"""Build a quarantine-only role-coverage probe set.

This artifact is deliberately not a training-set builder.  The four examples
cover the four currently missing/ambiguous ``に`` role labels with predicates
that do not occur in the active train corpus.  They remain quarantine until an
independent review records a decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, load_jsonl, validate_example

SCHEMA_VERSION = "role-coverage-quarantine.v1"
GENERATED_AT = "2026-08-11T00:00:00Z"


_CASES: tuple[dict[str, str], ...] = (
    {
        "case_id": "rcq-v1-target-001",
        "input": "端末Kが規格Zに適合した。端末Kは規格Zに適合したか。",
        "target_jir": (
            "事実 F1: 適合(主体=端末K, 対象=規格Z) = 真\n"
            "質問 Q1: 適合(主体=端末K, 対象=規格Z) = ?"
        ),
        "role": "対象",
    },
    {
        "case_id": "rcq-v1-agent-001",
        "input": "監査員に装置Kが封印された。装置Kは封印されたか。",
        "target_jir": (
            "事実 F1: 封印(主体=監査員, 対象=装置K) = 真\n"
            "質問 Q1: 封印(主体=監査員, 対象=装置K) = ?"
        ),
        "role": "主体",
    },
    {
        "case_id": "rcq-v1-recipient-001",
        "input": "研究室が資料庫に標本Kを寄託した。研究室は標本Kを寄託したか。",
        "target_jir": (
            "事実 F1: 寄託(主体=研究室, 相手=資料庫, 対象=標本K) = 真\n"
            "質問 Q1: 寄託(主体=研究室, 相手=資料庫, 対象=標本K) = ?"
        ),
        "role": "相手",
    },
    {
        "case_id": "rcq-v1-direction-001",
        "input": "処理系が新環境Zに移行した。処理系は新環境Zに移行したか。",
        "target_jir": (
            "事実 F1: 移行(主体=処理系, 方向=新環境Z) = 真\n"
            "質問 Q1: 移行(主体=処理系, 方向=新環境Z) = ?"
        ),
        "role": "方向",
    },
)


def _candidate_id(case: dict[str, str]) -> str:
    payload = "\n".join(
        (
            SCHEMA_VERSION,
            case["case_id"],
            normalize_text(case["input"]),
            case["target_jir"],
        )
    )
    return "cand-rolecov-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _metadata(case: dict[str, str], family: str) -> dict[str, Any]:
    candidate = _candidate_id(case)
    return {
        "annotation_contract": "jir-annotation-contract.v1+R6",
        "schema_version": SCHEMA_VERSION,
        "candidate_id": candidate,
        "source_example_id": case["case_id"],
        "root_example_id": case["case_id"],
        "ast_family_id": family,
        "source_dataset": SCHEMA_VERSION,
        "source_split": "quarantine",
        "persona": "hand_authored_role_probe",
        "generator_model": "hand-authored-spec-v1",
        "judge_model": "",
        "generator_prompt_version": "none",
        "judge_prompt_version": "pending-independent-review",
        "candidate_index": 0,
        "judge_verdict": "UNREVIEWED",
        "judge_confidence": 0.0,
        "judge_reason": "Independent review is required before promotion.",
        "mechanical_checks": {
            "single_line": True,
            "non_empty": True,
            "differs_from_original": True,
            "parse_validate_logic": True,
            "role_probe": case["role"],
        },
        "review_status": "pending",
        "review_method": "",
        "review_notes": "Quarantine-only probe; do not add to train or dev_eval.",
        "corpus_tier": "quarantine",
        "generated_at": GENERATED_AT,
    }


def build_examples() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in _CASES:
        family = ast_family_id(case["target_jir"])
        if not family:
            raise ValueError(f"cannot compute ast_family_id: {case['case_id']}")
        example = V2Example.from_jir(
            example_id=case["case_id"],
            input=case["input"],
            target_jir=case["target_jir"],
            answer="未レビューの役割カバレッジ検証用データです。",
            metadata=_metadata(case, family),
        )
        issues = validate_example(example)
        if issues:
            raise ValueError(f"invalid quarantine example {case['case_id']}: {issues}")
        rows.append(example.to_jsonable())
    return rows


def _identity_sets(paths: Iterable[Path]) -> tuple[set[str], set[str]]:
    inputs: set[str] = set()
    families: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for example in load_jsonl(path):
            inputs.add(normalize_text(example.input))
            family = ast_family_id(example.target_jir)
            if family:
                families.add(family)
    return inputs, families


def _predicates_from_ast(value: Any) -> set[str]:
    predicates: set[str] = set()
    if isinstance(value, dict):
        predicate = value.get("predicate")
        if isinstance(predicate, str) and predicate:
            predicates.add(predicate)
        for child in value.values():
            predicates.update(_predicates_from_ast(child))
    elif isinstance(value, list):
        for child in value:
            predicates.update(_predicates_from_ast(child))
    return predicates


def _predicate_set(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        predicate
        for example in load_jsonl(path)
        for predicate in _predicates_from_ast(example.target_ast.to_jsonable())
    }


def audit_against_held_out(
    rows: list[dict[str, Any]],
    paths: Iterable[Path],
    *,
    active_train: Path = ROOT / "examples/v2_corpus_train_v5.jsonl",
) -> None:
    input_ids, family_ids = _identity_sets(paths)
    train_predicates = _predicate_set(active_train)
    for row in rows:
        if normalize_text(str(row["input"])) in input_ids:
            raise ValueError(f"held-out input overlap: {row['id']}")
        family = str(row["metadata"].get("ast_family_id", ""))
        if family and family in family_ids:
            raise ValueError(f"held-out AST-family overlap: {row['id']}")
        metadata = row.get("metadata", {})
        if metadata.get("corpus_tier") != "quarantine":
            raise ValueError(f"non-quarantine row: {row['id']}")
        if metadata.get("review_status") != "pending":
            raise ValueError(f"review status is not pending: {row['id']}")
        probe_predicates = _predicates_from_ast(row.get("target_ast", {}))
        overlap = sorted(probe_predicates & train_predicates)
        if overlap:
            raise ValueError(
                f"active-train predicate overlap for {row['id']}: {', '.join(overlap)}"
            )


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "examples/quarantine/role_coverage_v1.jsonl",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write the versioned quarantine artifact; otherwise print a summary",
    )
    args = parser.parse_args()

    rows = build_examples()
    audit_against_held_out(
        rows,
        (
            ROOT / "examples/v2_dev_v4.jsonl",
            ROOT / "examples/v2_eval_phaseA.jsonl",
        ),
    )
    print(f"rows: {len(rows)}")
    print("roles:", ", ".join(str(row["metadata"]["mechanical_checks"]["role_probe"]) for row in rows))
    print("tier: quarantine (all rows)")
    print("review: pending (all rows)")
    if args.write:
        write_rows(rows, args.output)
        print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
