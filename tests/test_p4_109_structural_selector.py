"""Acceptance checks for the single, receipt-protected M4 measurement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from kotowake.v2.eval_boundaries import load_boundary_manifest
from kotowake.v2.eval_policy import resolve


ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = ROOT / "docs/evaluation/receipts/structural-selector-holdout-v2.receipt.json"
REPORT_PATH = ROOT / "docs/reports/v2-p4-109-structural-selector-v2.json"


def _load() -> tuple[dict, dict]:
    return (
        json.loads(RECEIPT_PATH.read_text(encoding="utf-8")),
        json.loads(REPORT_PATH.read_text(encoding="utf-8")),
    )


def test_m4_receipt_is_complete_and_matches_authenticated_holdout() -> None:
    receipt, _ = _load()
    policy = resolve("structural-selector-holdout-v2")
    boundary = load_boundary_manifest(policy.resolved_boundary())

    assert receipt["status"] == "complete"
    assert receipt["result"] == "pass"
    assert receipt["policy"] == policy.name
    assert receipt["one_shot"] == "receipt-created-before-holdout-row-read-no-retry"
    assert receipt["manifest_sha256"] == boundary.manifest_sha256
    assert receipt["dataset_sha256"] == boundary.source_sha256
    assert receipt["dataset_id"] == policy.dataset_id
    assert receipt["seeds"] == [0, 1, 2]


def test_m4_report_hash_and_two_arms_pass_all_zero_break_seeds() -> None:
    receipt, report = _load()
    digest = hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest()

    assert receipt["report_sha256"] == f"sha256:{digest}"
    assert report["status"] == "pass"
    assert report["all_required_arms_pass"] is True
    assert report["holdout_rows"] == 34

    baseline = report["baseline"]["top1_content_match"]
    for arm in ("A", "B"):
        rows = report["arms"][arm]
        assert [row["seed"] for row in rows] == [0, 1, 2]
        for row in rows:
            metrics = row["gated"]
            assert metrics["broke"] == 0
            assert metrics["fixed"] > 0
            assert metrics["top1_content_match"] > baseline
            assert metrics["gate_open_count"] > 0
            assert metrics["parse_rate"] == 1.0
            assert metrics["validate_rate"] == 1.0
            assert metrics["grounding_rate"] == 1.0


def test_m4_runner_has_no_dataset_or_report_override() -> None:
    source = (ROOT / "scripts/p4_109_structural_selector.py").read_text(encoding="utf-8")
    assert "--dataset" not in source
    assert "--report" not in source
    assert "_atomic_create(RECEIPT" in source
    assert "holdout_rows = _read_rows(HOLDOUT_POLICY)" in source
