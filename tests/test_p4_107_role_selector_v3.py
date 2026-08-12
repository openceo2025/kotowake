"""Acceptance checks for the real, sealed M3 v18 selector run."""

from __future__ import annotations

import json
from pathlib import Path

from kotowake.v2.eval_boundaries import load_boundary_manifest
from kotowake.v2.eval_policy import resolve

ROOT = Path(__file__).resolve().parents[1]


def test_m3_v18_failure_is_recorded_and_not_accepted() -> None:
    receipt = json.loads((ROOT / "docs/evaluation/receipts/role-selector-holdout-v18.receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["policy"] == "role-selector-holdout-v18"
    assert receipt["one_shot"] == "receipt-created-before-holdout-row-read-no-retry"
    assert not (ROOT / "docs/reports/v2-p4-107-role-selector-v18.json").exists()


def test_m3_v18_failed_receipt_matches_policy() -> None:
    policy = resolve("role-selector-holdout-v18")
    boundary = load_boundary_manifest(policy.resolved_boundary())
    receipt = json.loads((ROOT / "docs/evaluation/receipts/role-selector-holdout-v18.receipt.json").read_text(encoding="utf-8"))
    assert receipt["policy"] == policy.name
    assert receipt["manifest_sha256"] == boundary.manifest_sha256
    assert receipt["dataset_sha256"] == boundary.source_sha256


def test_m3_runner_is_real_and_has_no_dataset_or_report_override() -> None:
    source = (ROOT / "scripts/p4_107_role_selector_v3.py").read_text(encoding="utf-8")
    assert "MorphologyEncoder" in source
    assert "AutoModel.from_pretrained" in source
    assert "torch.manual_seed" in source
    assert "--report" not in source
    assert "--dataset" not in source


def test_m3_v19_one_shot_passes_all_required_seeds_and_arms() -> None:
    receipt = json.loads(
        (ROOT / "docs/evaluation/receipts/role-selector-holdout-v19.receipt.json").read_text(
            encoding="utf-8"
        )
    )
    report = json.loads(
        (ROOT / "docs/reports/v2-p4-107-role-selector-v19.json").read_text(
            encoding="utf-8"
        )
    )
    assert receipt["status"] == "complete"
    assert receipt["result"] == "pass"
    assert receipt["policy"] == "role-selector-holdout-v19"
    assert report["status"] == "pass"
    assert report["all_required_arms_pass"] is True
    assert report["holdout_rows"] == 70
    assert report["baseline"]["broke"] == 0
    assert report["baseline"]["top1_content_match"] == 20 / 70
    for arm in ("A", "B"):
        results = report["arms"][arm]
        assert [item["seed"] for item in results] == [0, 1, 2]
        for item in results:
            gated = item["gated"]
            assert gated["broke"] == 0
            assert gated["fixed"] > 0
            assert gated["top1_content_match"] > report["baseline"]["top1_content_match"]
            assert gated["gate_open_count"] > 0
            assert gated["parse_rate"] == 1.0
            assert gated["validate_rate"] == 1.0
            assert gated["grounding_rate"] == 1.0
