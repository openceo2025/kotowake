"""Offline contract checks for the bounded M3 role milestone."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_policy import resolve

ROOT = Path(__file__).resolve().parents[1]


def _rows(name: str) -> list[dict]:
    path = ROOT / "examples" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_role_corpus_policies_are_authenticated_and_balanced():
    expected = {
        "role-corpus-v2-train": ("role_corpus_v2_train", 280),
        "role-corpus-v2-candidate-dev": ("candidate_dev_v2", 70),
        "role-corpus-v2-selector-tune": ("selector_tune_v1", 70),
        "role-corpus-v2-selector-holdout": ("selector_holdout_v1", 70),
    }
    for policy_name, (split, count) in expected.items():
        evidence = require_policy(resolve(policy_name))
        assert evidence.record_count == count
        rows = _rows({
            "role_corpus_v2_train": "role_corpus_v2_train.jsonl",
            "candidate_dev_v2": "role_corpus_v2_candidate_dev.jsonl",
            "selector_tune_v1": "role_corpus_v2_selector_tune.jsonl",
            "selector_holdout_v1": "role_corpus_v2_selector_holdout.jsonl",
        }[split])
        assert len(rows) == count
        assert {row["metadata"]["eval_split"] for row in rows} == {split}


def test_role_corpus_has_no_root_or_family_overlap_between_splits():
    files = (
        "role_corpus_v2_train.jsonl",
        "role_corpus_v2_candidate_dev.jsonl",
        "role_corpus_v2_selector_tune.jsonl",
        "role_corpus_v2_selector_holdout.jsonl",
    )
    roots: dict[str, str] = {}
    families: dict[str, str] = {}
    for filename in files:
        split = filename.removesuffix(".jsonl")
        for row in _rows(filename):
            metadata = row["metadata"]
            root = metadata["root_example_id"]
            family = metadata["ast_family_id"]
            assert root not in roots or roots[root] == split
            assert family not in families or families[family] == split
            roots[root] = split
            families[family] = split
    assert len(roots) == 245
    assert len(families) == 490


def test_role_corpus_balances_roles_and_template_frequency():
    rows = []
    for filename in (
        "role_corpus_v2_train.jsonl",
        "role_corpus_v2_candidate_dev.jsonl",
        "role_corpus_v2_selector_tune.jsonl",
        "role_corpus_v2_selector_holdout.jsonl",
    ):
        rows.extend(_rows(filename))
    roles = Counter(row["metadata"]["mechanical_checks"]["role"] for row in rows)
    templates = Counter(row["metadata"]["mechanical_checks"]["template_id"] for row in rows)
    assert roles == Counter({role: 70 for role in ("主体", "対象", "相手", "場所", "方向", "時点", "目的")})
    assert max(templates.values()) <= 25
