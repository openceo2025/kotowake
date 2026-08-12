"""Contract lock for the proposed v19 M3 corpus, without materializing it."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_role_corpus_v19_dry_run as review


def test_v19_dry_run_review_passes_without_writing_a_holdout():
    result = review.audit()
    assert result["status"] == "pass"
    assert result["rows"] == 490
    assert result["typed_candidate_reachable"] == 490
    assert result["protected_artifact_reads"] == 0
    assert result["root_ast_predicate_overlap"] == 0
    assert result["max_template_fingerprint_count"] <= 10
