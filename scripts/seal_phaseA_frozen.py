"""Seal the already-consumed Phase-A frozen evaluation boundary.

This is a one-time migration for ``examples/v2_eval_phaseA.jsonl``. It emits
only hashes/identifiers and aggregate measurement metadata; no input or gold
text is copied. The pinned source hash makes the command fail closed if the
historical frozen set has changed.

After ``docs/reports/v2-eval-phaseA-seal.json`` exists, normal tests and split
audits must use that hash-only boundary rather than reopening the frozen gold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text

EXPECTED_DATASET_SHA256 = (
    "c715a0e09d603f7e6ea38513a699692e825e0d33d86af8af64d6ca71dbba6865"
)
EXPECTED_REPORT_SHA256 = (
    "f7683f4bdf51b9b7b1773ea12bf154a50e15b772c36010fd7a1953c981ac7eac"
)
EXPECTED_RECORDS = 369


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_seal(dataset: Path, report: Path) -> dict[str, Any]:
    dataset_sha = sha256_bytes(dataset.read_bytes())
    if dataset_sha != EXPECTED_DATASET_SHA256:
        raise ValueError(
            "Phase-A frozen dataset hash mismatch; refusing to inspect or reseal it"
        )
    report_sha = sha256_bytes(report.read_bytes())
    if report_sha != EXPECTED_REPORT_SHA256:
        raise ValueError("N5 aggregate report hash mismatch; refusing to issue receipt")

    rows = load_rows(dataset)
    if len(rows) != EXPECTED_RECORDS:
        raise ValueError(f"expected {EXPECTED_RECORDS} records, found {len(rows)}")

    ids = [str(row.get("id", "")) for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("frozen candidate IDs are missing or duplicated")

    input_hashes = sorted(
        sha256_text(normalize_text(str(row.get("input", "")))) for row in rows
    )
    families = sorted(ast_family_id(str(row.get("target_jir", ""))) for row in rows)
    if not all(families):
        raise ValueError("at least one frozen gold JIR has no stable AST-family ID")

    # The legacy set predates explicit semantic-root provenance. Its immutable
    # example ID is the only honest root boundary we can recover without a new
    # semantic annotation pass. AST-family hashes provide the content boundary.
    boundary = {
        "candidate_id": sorted(ids),
        "normalized_input_sha256": input_hashes,
        "root_example_id": sorted(ids),
        "ast_family_id": families,
    }
    return {
        "schema_version": "frozen-eval-seal.v1",
        "dataset_id": "v2_eval_phaseA",
        "dataset_path": dataset.as_posix(),
        "dataset_sha256": dataset_sha,
        "record_count": len(rows),
        "state": "consumed",
        "boundary_semantics": {
            "candidate_id": "legacy example id",
            "normalized_input_sha256": "sha256(NFKC + collapsed whitespace)",
            "root_example_id": "legacy example id; no retroactive semantic annotation",
            "ast_family_id": "canonical AST content hash",
        },
        "boundary": boundary,
        "final_measurement_receipt": {
            "measured_at": "2026-07-29T20:24:44+09:00",
            "commit": "7815c045a30ddb3b94d41d847d04be08f4bfb8cb",
            "aggregate_report_path": report.as_posix(),
            "aggregate_report_sha256": report_sha,
            "rule_only": {"matched": 99, "total": 369, "content_match": 0.268},
            "selector_mean_content_match": 0.178,
            "matcher_mean_content_match": 0.225,
            "decision": "rule_only",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Seal consumed Phase-A frozen set")
    parser.add_argument("--dataset", default="examples/v2_eval_phaseA.jsonl")
    parser.add_argument("--report", default="docs/reports/n5-frozen.txt")
    parser.add_argument("--output", default="docs/reports/v2-eval-phaseA-seal.json")
    args = parser.parse_args()

    seal = build_seal(Path(args.dataset), Path(args.report))
    rendered = json.dumps(seal, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output = Path(args.output)
    if output.exists():
        if output.read_text(encoding="utf-8") != rendered:
            raise SystemExit(f"{output} already exists with different content")
        print(f"verified existing seal: {output}")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    print(
        f"sealed {seal['record_count']} records; source sha256 "
        f"{seal['dataset_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
