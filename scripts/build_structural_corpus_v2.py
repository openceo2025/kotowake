"""Materialize structural corpus v2 after the v1 domain-contract correction.

v1 is retained as an unmeasured failed preflight artifact.  This script builds
v2 in memory from the clean-room generator and writes only new versioned paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_structural_corpus_v1 as v1
from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.eval_boundaries import build_boundary_manifest


SCHEMA = "structural-corpus-v2"


def _convert(row: dict) -> dict:
    target = str(row["target_jir"]).replace(" in 人:", " in 担当者:")
    old_id = str(row["id"])
    new_id = old_id.replace("structural-v1-", "structural-v2-")
    metadata = dict(row["metadata"])
    checks = dict(metadata["mechanical_checks"])
    metadata.update(
        {
            "schema_version": SCHEMA,
            "source_dataset": SCHEMA,
            "source_example_id": new_id,
            "root_example_id": metadata["root_example_id"].replace("structural-v1-", "structural-v2-"),
            "ast_family_id": ast_family_id(target),
            "candidate_id": "struct2-" + hashlib.sha256((new_id + normalize_text(str(row["input"]))).encode("utf-8")).hexdigest()[:24],
        }
    )
    split = str(metadata["eval_split"]).replace("structural_", "structural_v2_")
    metadata["eval_split"] = split
    metadata["source_split"] = split
    checks["rule_jir"] = checks["rule_jir"]
    metadata["mechanical_checks"] = checks
    example = V2Example.from_jir(
        example_id=new_id,
        input=str(row["input"]),
        target_jir=target,
        metadata=metadata,
    )
    issues = validate_example(example)
    if issues:
        raise ValueError(f"{new_id}: {issues}")
    return example.to_jsonable()


def build_rows() -> list[dict]:
    rows = [_convert(row) for row in v1.build_rows()]
    if len(rows) != 120:
        raise AssertionError(len(rows))
    return rows


def _write(rows: list[dict], name: str, split: str, role: str) -> None:
    path = ROOT / "examples" / f"{name}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    selected = [row for row in rows if row["metadata"]["eval_split"] == split]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected),
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    boundary = build_boundary_manifest(
        selected, role=role, dataset_id=name, source_sha256="sha256:" + digest
    )
    boundary_path = ROOT / "docs/evaluation/v2-boundaries" / f"{name}.boundary.json"
    boundary_path.write_text(
        json.dumps(boundary.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{name}: {len(selected)} rows; {boundary.manifest_sha256}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--approve-new-holdout", action="store_true")
    args = parser.parse_args()
    rows = build_rows()
    if not args.materialize:
        print(json.dumps({"status": "dry-run", "rows": len(rows)}, ensure_ascii=False))
        return 0
    if not args.approve_new_holdout:
        raise SystemExit("refusing structural v2 materialization without --approve-new-holdout")
    _write(rows, "structural_corpus_v2_train", "structural_v2_corpus_v1_train", "train")
    _write(rows, "structural_candidate_dev_v2", "structural_v2_candidate_dev_v1", "candidate_dev")
    _write(rows, "structural_selector_tune_v2", "structural_v2_selector_tune_v1", "candidate_dev")
    _write(rows, "structural_selector_holdout_v2", "structural_v2_selector_holdout_v1", "frozen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
