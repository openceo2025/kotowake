"""P4-105D/E role candidate-dev v1 acceptance tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from p4_105_m2_audit import measure  # noqa: E402
from promote_role_candidate_dev_v1 import (  # noqa: E402
    contract_review,
    load_rows,
    reachability_review,
)
from kotowake.v2.dataset_roles import (  # noqa: E402
    DatasetRole,
    DatasetRoleError,
    infer_role,
    require_policy,
    require_row_contract,
    require_training_source,
)
from kotowake.v2.eval_policy import resolve  # noqa: E402


ARTIFACT = ROOT / "examples/role_candidate_dev_v1.jsonl"
QUARANTINE = ROOT / "examples/quarantine/role_candidate_dev_v1.jsonl"


def test_role_candidate_dev_policy_is_authenticated_and_not_trainable():
    policy = resolve("role-candidate-dev-v1")
    evidence = require_policy(policy)
    assert evidence.role is DatasetRole.CANDIDATE_DEV
    assert evidence.record_count == 72
    assert require_row_contract(
        ARTIFACT,
        corpus_tier="probe",
        eval_split="candidate_dev",
        review_status="approved",
    ) == 72
    with pytest.raises(DatasetRoleError):
        require_training_source(ARTIFACT)


def test_candidate_dev_has_independent_review_and_full_oracle_reachability():
    quarantine = load_rows(QUARANTINE)
    contract = contract_review(quarantine)
    reachability = reachability_review(quarantine)
    assert contract["pass"] is True
    assert reachability["pass"] is True
    assert contract["rows"] == 72
    assert contract["role_counts"] == {role: 10 for role in ("主体", "対象", "相手", "場所", "方向", "時点", "目的")}
    assert reachability["rule_hits"] == 16
    assert reachability["oracle_hits"] == 72


def test_m2_audit_keeps_rule_first_and_reports_dev_gain():
    policy = resolve("role-candidate-dev-v1")
    rows = load_rows(policy.resolved_dataset())
    probe = measure(rows, label="candidate-dev-v1")
    assert probe["rule_first_preserved"] == 72
    assert probe["unreachable"] == {}
    assert probe["oracle_hits"] > probe["rule_hits"]
    assert probe["role_rows"] == 70


def test_quarantine_is_not_promoted_in_place():
    assert all(
        row["metadata"]["corpus_tier"] == "quarantine"
        and row["metadata"]["review_status"] == "pending"
        for row in load_rows(QUARANTINE)
    )
    assert infer_role(QUARANTINE).role is DatasetRole.UNKNOWN
