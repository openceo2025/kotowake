"""Independent, no-write audit for the proposed v19 role corpus.

The generator is imported only to obtain its in-memory rows.  Every contract
check below is implemented independently of the generator's split and count
helpers.  This script never opens an existing evaluation artifact and never
materializes the proposed holdout.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import build_role_corpus_v11 as generator
from kotowake.v2.p4_100 import generate_typed_candidates
from kotowake.v2.p4_100.harness import _content_match


EXPECTED_SPLITS = {
    "role_corpus_v19_train": 280,
    "role_candidate_dev_v19": 70,
    "role_selector_tune_v19": 70,
    "role_selector_holdout_v19": 70,
}
EXPECTED_ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")


def _sha256_rows(rows: list[dict]) -> str:
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit() -> dict:
    rows = generator.build_rows()
    if len(rows) != sum(EXPECTED_SPLITS.values()):
        raise AssertionError(f"row count: {len(rows)}")

    split_rows = collections.defaultdict(list)
    for row in rows:
        split_rows[row["metadata"]["eval_split"]].append(row)
    if {key: len(value) for key, value in split_rows.items()} != EXPECTED_SPLITS:
        raise AssertionError("split counts differ")

    role_counts = collections.Counter(
        row["metadata"]["mechanical_checks"]["role"] for row in rows
    )
    if role_counts != collections.Counter({role: 70 for role in EXPECTED_ROLES}):
        raise AssertionError(f"role balance: {role_counts}")

    fingerprints = collections.Counter(
        row["metadata"]["mechanical_checks"]["template_fingerprint"] for row in rows
    )
    if max(fingerprints.values()) > 10:
        raise AssertionError(f"template maximum: {max(fingerprints.values())}")

    for field in ("root_example_id", "ast_family_id"):
        by_split = {
            split: {row["metadata"][field] for row in members}
            for split, members in split_rows.items()
        }
        for left, left_values in by_split.items():
            for right, right_values in by_split.items():
                if left < right and left_values & right_values:
                    raise AssertionError(f"{field} overlap: {left}/{right}")

    roots = {
        split: {
            row["metadata"]["mechanical_checks"]["predicate_root"] for row in members
        }
        for split, members in split_rows.items()
    }
    for left, left_values in roots.items():
        for right, right_values in roots.items():
            if left < right and left_values & right_values:
                raise AssertionError(f"predicate overlap: {left}/{right}")

    protected_tokens = ("phaseA", "internal_test", "blind-v3", "blind_v3")
    protected_reads = sum(
        any(token in json.dumps(row, ensure_ascii=False) for token in protected_tokens)
        for row in rows
    )
    if protected_reads:
        raise AssertionError(f"protected-artifact token in {protected_reads} rows")

    unreachable = []
    for row in rows:
        metadata = row["metadata"]["mechanical_checks"]
        candidates = generate_typed_candidates(
            row["id"],
            row["input"],
            metadata["rule_jir"],
            max_candidates=64,
        ).candidates
        if not any(_content_match(row["target_jir"], candidate.jir) for candidate in candidates):
            unreachable.append(row["id"])
    if unreachable:
        raise AssertionError(f"unreachable: {unreachable[:5]}")

    return {
        "status": "pass",
        "rows": len(rows),
        "split_counts": dict(sorted((key, len(value)) for key, value in split_rows.items())),
        "role_counts": dict(sorted(role_counts.items())),
        "max_template_fingerprint_count": max(fingerprints.values()),
        "root_ast_predicate_overlap": 0,
        "protected_artifact_reads": 0,
        "typed_candidate_reachable": len(rows),
        "rows_sha256": "sha256:" + _sha256_rows(rows),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True, indent=2))
