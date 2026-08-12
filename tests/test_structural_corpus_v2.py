"""Contract checks for the clean-room M4 structural corpus."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_structural_corpus_v2 as audit


def test_structural_corpus_v2_audit_passes() -> None:
    result = audit.audit()
    assert result["status"] == "pass"
    assert result["reachable"] == result["reachable_total"] == 86
    assert result["holdout_rows_authenticated_without_open"] == 34
    assert result["overlap_counts"] == {
        "ast_family_id": 0,
        "predicate": 0,
        "root_example_id": 0,
    }
    assert result["max_template_fingerprint_count"] <= 10
