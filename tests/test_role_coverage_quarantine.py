from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_role_coverage_quarantine import (  # noqa: E402
    SCHEMA_VERSION,
    audit_against_held_out,
    build_examples,
)


def test_role_coverage_probe_is_deterministic_and_quarantine_only() -> None:
    first = build_examples()
    second = build_examples()

    assert first == second
    assert len(first) == 4
    assert {row["metadata"]["schema_version"] for row in first} == {SCHEMA_VERSION}
    assert {row["metadata"]["corpus_tier"] for row in first} == {"quarantine"}
    assert {row["metadata"]["review_status"] for row in first} == {"pending"}
    assert {row["metadata"]["mechanical_checks"]["role_probe"] for row in first} == {
        "対象",
        "主体",
        "相手",
        "方向",
    }


def test_role_coverage_probe_has_no_held_out_overlap() -> None:
    root = Path(__file__).resolve().parents[1]
    audit_against_held_out(
        build_examples(),
        (root / "examples/v2_dev_v4.jsonl", root / "examples/v2_eval_phaseA.jsonl"),
    )


def test_role_coverage_probe_predicates_are_absent_from_active_train() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = build_examples()
    audit_against_held_out(
        rows,
        (),
        active_train=root / "examples/v2_corpus_train_v5.jsonl",
    )
