"""Materialize train_v5 plus the reviewed role-coverage supplement.

The historical train_v5 file is read-only.  This command creates a new
versioned package and a hash-boundary manifest; it never rewrites the source
corpus or changes evaluation policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v2.eval_boundaries import build_boundary_manifest
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.corpus.provenance import ast_family_id, normalize_text

BASE = ROOT / "examples/v2_corpus_train_v5.jsonl"
SUPPLEMENT = ROOT / "examples/v2_corpus_train_rolecov_v1.jsonl"
DEFAULT_OUTPUT = ROOT / "examples/v2_corpus_train_v6_rolecov.jsonl"
DEFAULT_MANIFEST = ROOT / "docs/evaluation/v2-boundaries/train-active-v6-rolecov.boundary.json"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"empty corpus: {path}")
    return rows


def _identity(row: dict[str, Any]) -> tuple[str, str, str, str]:
    metadata = dict(row.get("metadata") or {})
    return (
        str(row.get("id", "")),
        normalize_text(str(row.get("input", ""))),
        str(metadata.get("root_example_id", "")),
        str(metadata.get("ast_family_id") or ast_family_id(str(row.get("target_jir", "")))),
    )


def validate_rows(
    rows: list[dict[str, Any]],
    label: str,
    *,
    require_valid: bool = True,
) -> None:
    seen_ids: set[str] = set()
    for row in rows:
        example_id, normalized_input, root_id, family_id = _identity(row)
        if not example_id or not normalized_input or not root_id or not family_id:
            raise ValueError(f"{label}: incomplete identity for {example_id!r}")
        if example_id in seen_ids:
            raise ValueError(f"{label}: duplicate example id {example_id}")
        seen_ids.add(example_id)
        example = V2Example.from_jsonable(row)
        issues = validate_example(example)
        if require_valid and issues:
            raise ValueError(f"{label}: invalid {example_id}: {issues}")


def build_rows(base_rows: list[dict[str, Any]], supplement_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Historical train_v5 contains known legacy validation warnings.  It is
    # immutable; only the newly reviewed supplement is held to the strict gate.
    validate_rows(base_rows, "train_v5", require_valid=False)
    validate_rows(supplement_rows, "rolecov supplement")
    base_keys = {
        key
        for row in base_rows
        for key in _identity(row)[1:]
    }
    for row in supplement_rows:
        overlap = [key for key in _identity(row)[1:] if key in base_keys]
        if overlap:
            raise ValueError(f"rolecov supplement overlaps train_v5: {row['id']}")
        metadata = dict(row.get("metadata") or {})
        if metadata.get("corpus_tier") != "train" or metadata.get("review_status") != "approved":
            raise ValueError(f"rolecov row is not approved train: {row['id']}")
    return [*base_rows, *supplement_rows]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_package(rows: list[dict[str, Any]], output: Path, manifest_path: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = build_boundary_manifest(
        rows,
        role="train",
        dataset_id="active-train-v6-rolecov",
        source_sha256="sha256:" + _sha256(output),
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2)
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--supplement", type=Path, default=SUPPLEMENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    rows = build_rows(load_rows(args.base), load_rows(args.supplement))
    write_package(rows, args.output, args.manifest)
    print(f"rows: {len(rows)}")
    print("base: train_v5 (unchanged)")
    print("supplement: train_rolecov_v1 (4 reviewed rows)")
    print(f"wrote: {args.output}")
    print(f"manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
