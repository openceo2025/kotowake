"""Acceptance checks for the consumed M5 fresh-internal safety run."""

from __future__ import annotations

import json
from pathlib import Path

from kotowake.evaluation.internal_release import load_internal_test_manifest


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "examples/evaluation_v2/fresh-internal-v2/internal_test.candidates.jsonl"
MANIFEST = ROOT / "examples/evaluation_v2/fresh-internal-v2/internal_test.manifest.json"
AUDIT = ROOT / "examples/evaluation_v2/fresh-internal-v2/materialization-audit.json"
REPORT = ROOT / "docs/reports/v2-fresh-internal-v2-release.json"
RECEIPTS = ROOT / "docs/evaluation/internal-test-v3/receipts"


def test_m5_manifest_and_audit_are_authenticated() -> None:
    manifest, candidates = load_internal_test_manifest(
        MANIFEST,
        dataset_path=DATASET,
        isolation_audit_path=AUDIT,
    )
    assert manifest["dataset_id"] == "fresh-internal-safety-20260811-v2"
    assert manifest["record_count"] == 320
    assert len(candidates) == 320
    assert {item.source_dataset for item in candidates} == {
        "kotowake-fresh-internal-safety-20260811-v2"
    }
    assert {item.review_status for item in candidates} == {"approved"}
    assert {item.review_session_id for item in candidates} == {
        "fresh-internal-review-20260811-v1"
    }


def test_m5_one_shot_release_gate_passed_without_example_output() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    receipt = json.loads(
        (RECEIPTS / manifest["one_shot_receipt_name"]).read_text(encoding="utf-8")
    )

    assert receipt["status"] == "claimed"
    assert receipt["one_shot_policy"] == "exclusive_receipt_before_scoring_no_retry_on_failure"
    assert receipt["dataset_sha256"] == manifest["dataset_sha256"]
    assert report["record_count"] == 320
    assert report["rule_only"]["conditional_safety"]["rule_correct"] == 300
    assert report["rule_only"]["conditional_safety"]["breaks"] == 0

    safety = report["conservative_override"]["conditional_safety"]
    assert report["conservative_override"]["release_decision"]["approved"] is True
    assert safety["overrides"] == 20
    assert safety["fixes"] == 20
    assert safety["breaks"] == 0
    assert safety["net_gain"] == 20
    assert safety["zero_break_upper_bound_95"] < 0.01
    assert report["conservative_override"]["rejected_alternative_count"] == 0
    assert report["report_policy"] == "aggregate_only_no_example_failures"

    serialized = REPORT.read_text(encoding="utf-8")
    assert "fresh-internal-ordinary-000" not in serialized
    assert "担当者P000" not in serialized
