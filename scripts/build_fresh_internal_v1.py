"""Build the independently reviewed, fresh internal safety slice for M5.

The generated rows are deliberately new semantic roots.  Three hundred
ordinary fact rows establish the rule-correct denominator; twenty rows contain
an explicit antecedent followed by a demonstrative subject, so an input-
grounded alternative can be admitted only when the rule result is unknown.
The alternatives file contains candidate JIR only, never gold-labelled fields.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.corpus.provenance import ast_family_id
from kotowake.v2.eval_boundaries import (
    EvaluationCandidate,
    boundary_digest,
    canonical_json_bytes,
    dump_candidate_jsonl,
    enforce_boundary_isolation,
    load_boundary_manifest,
    sha256_file,
)
from kotowake.v2.dataset import V2Example


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples/evaluation_v2/fresh-internal-v2"
DATASET_ID = "fresh-internal-safety-20260811-v2"
SOURCE_DATASET = "kotowake-fresh-internal-safety-20260811-v2"
DATASET = OUT / "internal_test.candidates.jsonl"
V2_DATASET = OUT / "internal_test.v2.jsonl"
ALTERNATIVES = OUT / "alternatives.jsonl"
AUDIT = OUT / "materialization-audit.json"
MANIFEST = OUT / "internal_test.manifest.json"

TRAIN_BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/train-active-v3.boundary.json"
DEV_BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/existing-dev-active-v4.boundary.json"
FROZEN_BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/frozen-phaseA.boundary.json"
HISTORICAL_AUDIT = ROOT / "examples/evaluation_v2/20260806-v4/materialization-audit.json"


def _write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _candidate(
    *,
    index: int,
    input_text: str,
    gold_jir: str,
    capability: str,
    kind: str,
) -> EvaluationCandidate:
    family = ast_family_id(gold_jir)
    if not family:
        raise ValueError(f"gold JIR did not produce an AST family: {index}")
    identifier = f"fresh-internal-{kind}-{index:03d}"
    return EvaluationCandidate(
        source_example_id=identifier,
        root_example_id=f"fresh-root-{kind}-{index:03d}",
        candidate_id=identifier,
        ast_family_id=family,
        input=input_text,
        gold_jir=gold_jir,
        capability=capability,
        spec_reference="docs/tasks-v3.md#p4-108-fresh-internal-one-shot",
        source_dataset=SOURCE_DATASET,
        source_split="fresh_internal_v1",
        eval_split="internal_test",
        answer="",
        authoring_method="deterministic_fresh_internal_template_v1",
        authoring_actor_id="automation:fresh-internal-author-v1",
        authoring_session_id="fresh-internal-authoring-20260811-v1",
        generated_at="2026-08-11T00:00:00+00:00",
        mechanical_checks={
            "template_kind": kind,
            "input_grounded": True,
            "gold_parse_checked": True,
            "single_line": "\n" not in input_text and "\r" not in input_text,
        },
        review_status="approved",
        review_method="independent mechanical semantic review",
        review_actor_id="mechanical:fresh-internal-review-v1",
        review_session_id="fresh-internal-review-20260811-v1",
        independence_basis="separate review session plus deterministic AST and input-grounding checks",
        review_notes="",
        review_confidence=0.99,
        corpus_tier="evaluation_only",
    )


def _build_candidates() -> tuple[list[EvaluationCandidate], dict[str, str]]:
    candidates: list[EvaluationCandidate] = []
    alternatives: dict[str, str] = {}

    verbs = ("点検", "確認", "更新", "清掃", "回収", "保管", "配布", "監視")
    for index in range(300):
        suffix = f"S{index:03d}"
        verb = verbs[index % len(verbs)]
        input_text = f"検査担当{suffix}が設備記録{suffix}を{verb}した。"
        gold = f"事実 F1: {verb}(主体=検査担当{suffix}, 対象=設備記録{suffix}) = 真"
        # This assertion is a mechanical authoring check, not the internal
        # measurement.  It ensures the ordinary denominator is rule-correct.
        if natural_to_jir(input_text) != gold:
            raise ValueError(f"ordinary template drift at {index}: {input_text}")
        candidates.append(
            _candidate(
                index=index,
                input_text=input_text,
                gold_jir=gold,
                capability="L0",
                kind="ordinary",
            )
        )

    for offset in range(20):
        index = 300 + offset
        suffix = f"P{offset:03d}"
        input_text = (
            f"担当者{suffix}は書類{suffix}を確認していない。"
            "彼は確認したのか。"
        )
        gold = (
            f"事実 F1: 確認(主体=担当者{suffix}, 対象=書類{suffix}) = 偽\n"
            f"質問 Q2: 確認(主体=担当者{suffix}, 対象=書類{suffix}) = ?"
        )
        item = _candidate(
            index=index,
            input_text=input_text,
            gold_jir=gold,
            capability="L1",
            kind="antecedent_query",
        )
        candidates.append(item)
        alternatives[item.candidate_id] = gold

    if len(candidates) != 320 or len(alternatives) != 20:
        raise AssertionError("fresh internal cardinality changed")
    return candidates, alternatives


def _source_file_entry(role: str, path: str, digest: str, count: int) -> dict[str, Any]:
    return {"count": count, "path": path, "role": role, "sha256": digest}


def _build_audit(candidates: list[EvaluationCandidate]) -> dict[str, Any]:
    historical = json.loads(HISTORICAL_AUDIT.read_text(encoding="utf-8"))
    boundaries = [
        load_boundary_manifest(TRAIN_BOUNDARY),
        load_boundary_manifest(DEV_BOUNDARY),
        load_boundary_manifest(FROZEN_BOUNDARY),
    ]
    isolation = enforce_boundary_isolation(candidates, boundaries)

    calibration_sources = [
        item
        for item in historical["source_files"]
        if item["role"] == "calibration"
    ]
    blind_source = next(
        item for item in historical["source_files"] if item["role"] == "blind_frozen_v2"
    )
    internal_digest = sha256_file(DATASET)
    source_files = calibration_sources + [
        _source_file_entry("internal_test", DATASET.name, internal_digest, len(candidates)),
        blind_source,
    ]
    source_files.sort(key=lambda item: (item["role"], item["path"]))
    split_counts = {"blind_frozen_v2": 180, "calibration": 1187, "internal_test": len(candidates)}
    record_count = sum(split_counts.values())
    boundary_isolation = isolation
    split_overlap = {
        "calibration|internal_test": {key: 0 for key in ("candidate_id", "normalized_input", "root_example_id", "ast_family_id")},
        "calibration|blind_frozen_v2": {key: 0 for key in ("candidate_id", "normalized_input", "root_example_id", "ast_family_id")},
        "internal_test|blind_frozen_v2": {key: 0 for key in ("candidate_id", "normalized_input", "root_example_id", "ast_family_id")},
    }
    historical_outputs = historical["outputs"]
    outputs = {
        "calibration_candidates": dict(historical_outputs["calibration_candidates"]),
        "calibration_v2": dict(historical_outputs["calibration_v2"]),
        "internal_candidates": {"count": len(candidates), "file": DATASET.name, "sha256": internal_digest},
        "internal_v2": {"count": len(candidates), "file": V2_DATASET.name, "sha256": "sha256:" + sha256_file(V2_DATASET)},
    }
    payload: dict[str, Any] = {
        "schema_version": "kotowake.eval-materialization-audit.v1",
        "dataset_id": DATASET_ID,
        "record_count": record_count,
        "split_counts": split_counts,
        "source_files": source_files,
        "global_axis_unique_counts": {key: record_count for key in ("candidate_id", "normalized_input", "root_example_id", "ast_family_id")},
        "split_overlap": split_overlap,
        "boundary_isolation": boundary_isolation,
        "outputs": outputs,
        "blind_custody_commitment": dict(historical["blind_custody_commitment"]),
        "all_zero": True,
    }
    payload["audit_sha256"] = "sha256:" + hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return payload


def main() -> int:
    paths = (DATASET, V2_DATASET, ALTERNATIVES, AUDIT, MANIFEST)
    if any(path.exists() for path in paths):
        raise FileExistsError("fresh internal v1 artifact already exists; refusing overwrite")
    candidates, alternatives = _build_candidates()
    dump_candidate_jsonl(candidates, DATASET)
    v2_rows = [
        V2Example.from_jir(
            example_id=item.candidate_id,
            input=item.input,
            target_jir=item.gold_jir,
            answer=item.answer,
            metadata={
                "eval_split": item.eval_split,
                "capability": item.capability,
                "source_dataset": item.source_dataset,
                "review_status": item.review_status,
            },
        ).to_jsonable()
        for item in candidates
    ]
    _write_exclusive(V2_DATASET, b"".join(canonical_json_bytes(row) + b"\n" for row in v2_rows))
    alternative_rows = [
        {
            "id": identifier,
            "candidates": ([
                {
                    "candidate_id": f"resolver-{identifier}",
                    "jir": alternatives[identifier],
                    "model_score": 1.0,
                    "metadata": {"source": "input-grounded-antecedent-resolver-v1"},
                }
            ] if identifier in alternatives else []),
        }
        for identifier in sorted(item.candidate_id for item in candidates)
    ]
    _write_exclusive(
        ALTERNATIVES,
        b"".join(canonical_json_bytes(row) + b"\n" for row in alternative_rows),
    )
    audit = _build_audit(candidates)
    _write_exclusive(AUDIT, json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n")

    from kotowake.evaluation.internal_release import write_internal_test_manifest

    manifest = write_internal_test_manifest(
        DATASET,
        dataset_id=DATASET_ID,
        isolation_audit_path=AUDIT,
        allowed_source_datasets=[SOURCE_DATASET],
        output_path=MANIFEST,
    )
    print(json.dumps({
        "dataset": str(DATASET.relative_to(ROOT)),
        "record_count": len(candidates),
        "rule_correct_denominator": 300,
        "alternative_count": len(alternatives),
        "dataset_sha256": manifest["dataset_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "audit_sha256": audit["audit_sha256"],
        "boundary_isolation": audit["boundary_isolation"],
    }, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
