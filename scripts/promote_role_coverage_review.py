"""Promote the reviewed role-coverage probe into a versioned train supplement.

The quarantine source is never edited.  Promotion is explicit and requires a
recorded human-review method; the output remains a separate supplement rather
than silently replacing or rewriting the active train corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_role_coverage_quarantine import audit_against_held_out
from kotowake.v2.dataset import V2Example, validate_example

REVIEW_METHOD = "human_user_japanese_speaker"
EXPECTED_ROLES = frozenset({"対象", "主体", "相手", "方向"})


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("review source is empty")
    return rows


def promote_rows(rows: list[dict[str, Any]], review_method: str) -> list[dict[str, Any]]:
    if not review_method.strip():
        raise ValueError("review_method is required")
    role_set = {
        str(row.get("metadata", {}).get("mechanical_checks", {}).get("role_probe", ""))
        for row in rows
    }
    if role_set != EXPECTED_ROLES:
        raise ValueError(f"review role set mismatch: {sorted(role_set)}")

    promoted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in rows:
        row_copy = dict(row)
        row_id = str(row_copy.get("id", ""))
        if not row_id or row_id in seen_ids:
            raise ValueError(f"duplicate or missing row id: {row_id!r}")
        seen_ids.add(row_id)
        metadata = dict(row_copy.get("metadata") or {})
        if metadata.get("corpus_tier") != "quarantine":
            raise ValueError(f"row is not quarantine: {row_id}")
        if metadata.get("review_status") != "pending":
            raise ValueError(f"row is not pending: {row_id}")

        example = V2Example.from_jsonable(row_copy)
        issues = validate_example(example)
        if issues:
            raise ValueError(f"invalid reviewed row {row_id}: {issues}")

        metadata.update(
            {
                "corpus_tier": "train",
                "source_split": "train_rolecov_v1",
                "review_status": "approved",
                "review_method": review_method,
                "review_notes": (
                    "All four role labels were confirmed by a Japanese-speaking human reviewer."
                ),
                "judge_verdict": "ACCEPT",
                "judge_reason": "Human review confirmed the intended semantic role.",
                "promoted_from_tier": "quarantine",
                "promotion_version": "role-coverage-train.v1",
            }
        )
        row_copy["metadata"] = metadata
        promoted.append(row_copy)
    return promoted


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "examples/quarantine/role_coverage_v1.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "examples/v2_corpus_train_rolecov_v1.jsonl",
    )
    parser.add_argument("--review-method", required=True)
    args = parser.parse_args()

    rows = load_rows(args.source)
    audit_against_held_out(
        rows,
        (ROOT / "examples/v2_dev_v4.jsonl", ROOT / "examples/v2_eval_phaseA.jsonl"),
        active_train=ROOT / "examples/v2_corpus_train_v5.jsonl",
    )
    promoted = promote_rows(rows, args.review_method)
    write_rows(promoted, args.output)
    print(f"rows: {len(promoted)}")
    print("tier: train supplement (separate from train_v5)")
    print(f"review_method: {args.review_method}")
    print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
