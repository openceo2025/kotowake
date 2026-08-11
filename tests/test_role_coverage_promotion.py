from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_role_coverage_quarantine import build_examples  # noqa: E402
from promote_role_coverage_review import promote_rows  # noqa: E402


def test_human_review_promotes_only_a_separate_train_supplement() -> None:
    rows = promote_rows(build_examples(), "human_user_japanese_speaker")

    assert len(rows) == 4
    assert {row["metadata"]["corpus_tier"] for row in rows} == {"train"}
    assert {row["metadata"]["review_status"] for row in rows} == {"approved"}
    assert {row["metadata"]["review_method"] for row in rows} == {
        "human_user_japanese_speaker"
    }
    assert {row["metadata"]["source_split"] for row in rows} == {
        "train_rolecov_v1"
    }
    assert {row["metadata"]["promoted_from_tier"] for row in rows} == {"quarantine"}


def test_promotion_rejects_unreviewed_role_set() -> None:
    rows = build_examples()
    rows[0]["metadata"]["mechanical_checks"]["role_probe"] = "曖昧"

    try:
        promote_rows(rows, "human_user_japanese_speaker")
    except ValueError as exc:
        assert "role set mismatch" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("unreviewed role set was promoted")
