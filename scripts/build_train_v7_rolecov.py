"""Materialize the corrected role-coverage train successor.

The v6 package is historical and immutable.  This builder re-materializes the
four already reviewed rows with a train-owned schema and regenerated
AST/logic/trace/answer fields, then combines them with the unchanged train_v5
source.  It never reads evaluation gold and never rewrites an existing file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.eval_boundaries import build_boundary_manifest
from kotowake.v2.verbalizer_baseline import render_trace_baseline_answer

BASE = ROOT / "examples/v2_corpus_train_v5.jsonl"
SOURCE = ROOT / "examples/v2_corpus_train_rolecov_v1.jsonl"
DEFAULT_SUPPLEMENT = ROOT / "examples/v2_corpus_train_rolecov_v2.jsonl"
DEFAULT_OUTPUT = ROOT / "examples/v2_corpus_train_v7_rolecov.jsonl"
DEFAULT_MANIFEST = ROOT / "docs/evaluation/v2-boundaries/train-active-v7-rolecov.boundary.json"

TRAIN_SCHEMA = "role-coverage-train.v2"
TRAIN_SPLIT = "train_rolecov_v2"
PROMOTION_VERSION = "role-coverage-train.v2"
GENERATED_AT = "2026-08-11T00:00:00Z"
REVIEW_METHOD = "human_user_japanese_speaker+mechanical_recompute"
EXPECTED_ROLES = frozenset({"対象", "主体", "相手", "方向"})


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


def _reviewed_role_set(rows: list[dict[str, Any]]) -> set[str]:
    return {
        str(row.get("metadata", {}).get("mechanical_checks", {}).get("role_probe", ""))
        for row in rows
    }


def _correct_reviewed_row(row: dict[str, Any]) -> dict[str, Any]:
    row_id = str(row.get("id", ""))
    if not row_id:
        raise ValueError("rolecov row has no id")
    metadata = dict(row.get("metadata") or {})
    if metadata.get("corpus_tier") != "train":
        raise ValueError(f"rolecov row is not train: {row_id}")
    if metadata.get("review_status") != "approved":
        raise ValueError(f"rolecov row is not approved: {row_id}")
    if not metadata.get("review_method"):
        raise ValueError(f"rolecov row has no review method: {row_id}")

    # Recompute every derived field from the reviewed JIR.  The human decision
    # is the role label in the target JIR; the mechanical fields are not copied
    # as proof from the historical quarantine artifact.
    example = V2Example.from_jir(
        example_id=row_id,
        input=str(row["input"]),
        target_jir=str(row["target_jir"]),
        metadata=metadata,
    )
    example = replace(example, answer=render_trace_baseline_answer(example))
    issues = validate_example(example)
    if issues:
        raise ValueError(f"invalid recomputed row {row_id}: {issues}")

    role = str(metadata.get("mechanical_checks", {}).get("role_probe", ""))
    if role not in EXPECTED_ROLES:
        raise ValueError(f"unexpected reviewed role {role!r}: {row_id}")

    updated = dict(metadata)
    updated.update(
        {
            "annotation_contract": "jir-annotation-contract.v1+R6",
            "schema_version": TRAIN_SCHEMA,
            "source_dataset": "v2_corpus_train_rolecov_v2",
            "source_split": TRAIN_SPLIT,
            "generated_at": GENERATED_AT,
            "corpus_tier": "train",
            "review_status": "approved",
            "review_method": REVIEW_METHOD,
            "reviewer_kind": "human_japanese_speaker",
            "review_notes": (
                "Role labels were confirmed by a Japanese-speaking human reviewer; "
                "AST, logic_result, Trace and answer were independently recomputed."
            ),
            "judge_verdict": "ACCEPT",
            "judge_reason": "Human role review plus deterministic recomputation passed.",
            "judge_confidence": 1.0,
            "judge_model": "human-review",
            "judge_prompt_version": "not_applicable_human_review.v1",
            "mechanical_review_method": "V2Example.from_jir+validate_example+trace_baseline",
            "promotion_version": PROMOTION_VERSION,
            "promoted_from_tier": "quarantine",
            "ast_family_id": ast_family_id(example.target_jir),
            "mechanical_checks": {
                **dict(metadata.get("mechanical_checks") or {}),
                "parse_validate_logic": True,
                "trace_recomputed": True,
                "answer_recomputed": True,
                "role_probe": role,
            },
        }
    )
    result = example.to_jsonable()
    result["metadata"] = updated
    return result


def build_supplement(source_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if _reviewed_role_set(source_rows) != EXPECTED_ROLES:
        raise ValueError(
            f"review role set mismatch: {sorted(_reviewed_role_set(source_rows))}"
        )
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for row in source_rows:
        identity = _identity(row)
        if identity[0] in seen:
            raise ValueError(f"duplicate rolecov id: {identity[0]}")
        seen.add(identity[0])
        output.append(_correct_reviewed_row(row))
    return output


def _validate_rows(rows: list[dict[str, Any]], label: str, *, strict: bool) -> None:
    seen: set[str] = set()
    for row in rows:
        identity = _identity(row)
        if any(not value for value in identity):
            raise ValueError(f"{label}: incomplete identity: {identity[0]!r}")
        if identity[0] in seen:
            raise ValueError(f"{label}: duplicate id: {identity[0]}")
        seen.add(identity[0])
        if strict:
            issues = validate_example(V2Example.from_jsonable(row))
            if issues:
                raise ValueError(f"{label}: invalid {identity[0]}: {issues}")


def build_package(
    base_rows: list[dict[str, Any]], supplement_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    _validate_rows(base_rows, "train_v5", strict=False)
    _validate_rows(supplement_rows, "rolecov v2", strict=True)
    base_keys = {key for row in base_rows for key in _identity(row)[1:]}
    for row in supplement_rows:
        overlap = [key for key in _identity(row)[1:] if key in base_keys]
        if overlap:
            raise ValueError(f"rolecov v2 overlaps train_v5: {row['id']}")
    return [*base_rows, *supplement_rows]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_manifest(rows: list[dict[str, Any]], output: Path, manifest_path: Path) -> None:
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing manifest: {manifest_path}")
    manifest = build_boundary_manifest(
        rows,
        role="train",
        dataset_id="active-train-v7-rolecov",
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
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--supplement", type=Path, default=DEFAULT_SUPPLEMENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    supplement = build_supplement(load_rows(args.source))
    write_jsonl(supplement, args.supplement)
    package = build_package(load_rows(args.base), supplement)
    write_jsonl(package, args.output)
    write_manifest(package, args.output, args.manifest)

    print(f"supplement rows: {len(supplement)}")
    print(f"package rows: {len(package)}")
    print(f"package sha256: sha256:{_sha256(args.output)}")
    print(f"supplement: {args.supplement}")
    print(f"package: {args.output}")
    print(f"manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
