"""Contract checks for the clean-room v18 role corpus.

The sealed holdout JSONL is intentionally not opened here.  Its one-shot
measurement is owned by the M3 runner after the receipt is claimed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from kotowake.v2.eval_boundaries import load_boundary_manifest
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100 import generate_typed_candidates


ROOT = Path(__file__).resolve().parents[1]
NON_HOLDOUT = {
    "role-corpus-v18-train": ("examples/role_corpus_v18_train.jsonl", 280, "train"),
    "role-candidate-dev-v18": ("examples/role_candidate_dev_v18.jsonl", 70, "candidate_dev"),
    "role-selector-tune-v18": ("examples/role_selector_tune_v18.jsonl", 70, "candidate_dev"),
}
ROLES = {"主体", "対象", "相手", "場所", "方向", "時点", "目的"}


def _rows(path: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_v16_policies_and_boundaries_are_authenticated_without_holdout_rows() -> None:
    for name, (path, count, role) in NON_HOLDOUT.items():
        policy = resolve(name)
        assert policy.record_count == count
        assert policy.role == role
        boundary = load_boundary_manifest(policy.resolved_boundary())
        assert boundary.manifest_sha256 == policy.boundary_commitment
        assert len(_rows(path)) == count

    holdout = resolve("role-selector-holdout-v18")
    boundary = load_boundary_manifest(holdout.resolved_boundary())
    assert holdout.record_count == 70
    assert boundary.manifest_sha256 == holdout.boundary_commitment


def test_v16_balance_and_real_template_frequencies() -> None:
    for _name, (path, count, _role) in NON_HOLDOUT.items():
        rows = _rows(path)
        assert len(rows) == count
        assert {row["metadata"]["mechanical_checks"]["role"] for row in rows} == ROLES
        assert all(
            sum(1 for row in rows if row["metadata"]["mechanical_checks"]["role"] == role)
            == count // 7
            for role in ROLES
        )
        fingerprints: dict[str, int] = {}
        conditional = 0
        for row in rows:
            checks = row["metadata"]["mechanical_checks"]
            fingerprints[checks["template_fingerprint"]] = fingerprints.get(checks["template_fingerprint"], 0) + 1
            conditional += checks["surface_type"].startswith("conditional")
        assert max(fingerprints.values()) <= math.floor(count * 0.05)
        assert count * 0.4 <= conditional <= count * 0.6


def test_v16_split_roots_and_predicates_are_disjoint() -> None:
    rows = sum((_rows(path) for path, _count, _role in NON_HOLDOUT.values()), [])
    roots = [row["metadata"]["root_example_id"] for row in rows]
    predicates = [row["metadata"]["mechanical_checks"]["predicate_root"] for row in rows]
    root_counts: dict[str, int] = {}
    for root in roots:
        root_counts[root] = root_counts.get(root, 0) + 1
    assert set(root_counts.values()) == {2}
    predicate_counts: dict[str, int] = {}
    for predicate in predicates:
        predicate_counts[predicate] = predicate_counts.get(predicate, 0) + 1
    assert set(predicate_counts.values()) == {2}
    assert not any("role-corpus-v6" in value for value in roots)


def test_v16_candidate_dev_oracle_reaches_every_gold() -> None:
    for row in _rows("examples/role_candidate_dev_v16.jsonl"):
        checks = row["metadata"]["mechanical_checks"]
        candidates = generate_typed_candidates(
            row["id"], row["input"], checks["rule_jir"], max_candidates=64, depth=2
        )
        assert row["target_jir"] in candidates.jirs, row["id"]


def test_v16_builder_is_clean_room() -> None:
    source = (ROOT / "scripts/build_role_corpus_v11.py").read_text(encoding="utf-8")
    for forbidden in ("v2_eval_phaseA", "internal_test", "blind-v2", "calibration"):
        assert forbidden not in source
