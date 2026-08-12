"""Acceptance checks for the clean-room M2 role probe."""

from __future__ import annotations

import json
from pathlib import Path

from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_policy import resolve

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "examples/role_candidate_dev_v2.jsonl"


def _rows() -> list[dict]:
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_m2_v2_policy_is_authenticated_and_clean_room():
    evidence = require_policy(resolve("role-candidate-dev-v2"))
    assert evidence.record_count == 72
    assert len(_rows()) == 72
    report = (ROOT / "docs/reports/v2-p4-105-m2-v2-review.md").read_text(encoding="utf-8")
    assert "protected-artifact reads: 0" in report


def test_m2_v2_promoted_rows_are_probe_only_and_complete():
    rows = _rows()
    assert {row["metadata"]["corpus_tier"] for row in rows} == {"probe"}
    assert {row["metadata"]["review_status"] for row in rows} == {"approved"}
    assert all(row["metadata"]["judge_verdict"] == "ACCEPT" for row in rows)
    assert all("pending" not in row["answer"] for row in rows)
    assert all(row["metadata"]["mechanical_checks"]["source_role_contract"] for row in rows)
    assert all(row["metadata"]["mechanical_checks"]["converter_reachability_review"] for row in rows)
