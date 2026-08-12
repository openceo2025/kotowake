"""One-shot internal release measurement contract."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

import kotowake.evaluation.internal_release as internal_release
from kotowake.evaluation.internal_release import (
    FRESH_INTERNAL_SOURCE_DATASETS,
    build_internal_test_manifest,
    load_internal_test_manifest,
    measure_internal_test_once,
    write_internal_test_manifest,
)
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.eval_boundaries import (
    EvaluationCandidate,
    canonical_json_bytes,
    dump_candidate_jsonl,
)

SAFE_SOURCE = "kotowake-rule-safe-eval-supplement-20260801-v2"
RESIDUAL_SOURCE = "kotowake-residual-eval-supplement-20260801-v1"


def _approved(
    identifier: str,
    *,
    input_text: str,
    gold_jir: str,
    source_dataset: str = SAFE_SOURCE,
) -> EvaluationCandidate:
    return EvaluationCandidate(
        source_example_id=identifier,
        root_example_id=f"root-{identifier}",
        candidate_id=identifier,
        ast_family_id=f"family-{identifier}",
        input=input_text,
        gold_jir=gold_jir,
        capability="L0",
        spec_reference="docs/jir-format.md",
        source_dataset=source_dataset,
        source_split="internal_test",
        eval_split="internal_test",
        authoring_actor_id="agent:author",
        authoring_session_id="session:author",
        generated_at="2026-08-01T00:00:00+00:00",
        review_status="approved",
        review_method="independent model review",
        review_actor_id="model:reviewer",
        review_session_id="session:reviewer",
        independence_basis="different model and session",
        review_confidence=0.99,
        corpus_tier="evaluation_only",
    )


def _write_dataset(tmp_path, candidates):
    path = tmp_path / "internal_test.candidates.jsonl"
    dump_candidate_jsonl(candidates, path)
    return path


def _write_audit(tmp_path, dataset, *, record_count):
    path = tmp_path / "internal_test_v2.isolation.json"
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    boundary_manifests = {
        "train": {
            "dataset_id": "active-train-v3",
            "manifest_sha256": "sha256:" + "a" * 64,
            "record_count": 2370,
            "derivations": {
                "candidate_id": "exact",
                "normalized_input": "normalized",
                "root_example_id": "exact",
                "ast_family_id": "exact",
            },
        },
        "existing_dev": {
            "dataset_id": "active-dev-v4",
            "manifest_sha256": "sha256:" + "b" * 64,
            "record_count": 366,
            "derivations": {
                "candidate_id": "exact",
                "normalized_input": "normalized",
                "root_example_id": "exact",
                "ast_family_id": "exact",
            },
        },
        "frozen": {
            "dataset_id": "consumed-phase-a",
            "manifest_sha256": "sha256:" + "c" * 64,
            "record_count": 369,
            "derivations": {
                "candidate_id": "sealed",
                "normalized_input": "sealed",
                "root_example_id": "sealed",
                "ast_family_id": "sealed",
            },
        },
    }
    audit = {
        "schema_version": "kotowake.eval-materialization-audit.v1",
        "dataset_id": "internal-test-v2-unit",
        "all_zero": True,
        "record_count": record_count + 2,
        "global_axis_unique_counts": {
            "candidate_id": record_count + 2,
            "normalized_input": record_count + 2,
            "root_example_id": record_count + 2,
            "ast_family_id": record_count + 2,
        },
        "split_counts": {
            "calibration": 1,
            "internal_test": record_count,
            "blind_frozen_v2": 1,
        },
        "source_files": [
            {
                "role": "blind_frozen_v2",
                "path": "custody/blind.jsonl",
                "sha256": "sha256:" + "e" * 64,
                "count": 1,
            },
            {
                "role": "calibration",
                "path": "safe/calibration.jsonl",
                "sha256": "sha256:" + "d" * 64,
                "count": 1,
            },
            {
                "role": "internal_test",
                "path": "safe/internal.jsonl",
                "sha256": "sha256:" + digest,
                "count": record_count,
            },
        ],
        "split_overlap": {
            "calibration|internal_test": {
                "candidate_id": 0,
                "normalized_input": 0,
                "root_example_id": 0,
                "ast_family_id": 0,
            },
            "calibration|blind_frozen_v2": {
                "candidate_id": 0,
                "normalized_input": 0,
                "root_example_id": 0,
                "ast_family_id": 0,
            },
            "internal_test|blind_frozen_v2": {
                "candidate_id": 0,
                "normalized_input": 0,
                "root_example_id": 0,
                "ast_family_id": 0,
            },
        },
        "boundary_isolation": {
            "all_zero": True,
            "required_roles": ["train", "existing_dev", "frozen"],
            "boundary_manifests": boundary_manifests,
            "boundary_overlap": {
                "train|existing_dev": {},
                "train|frozen": {},
                "existing_dev|frozen": {},
            },
            "candidate_overlap": {
                "train": {},
                "existing_dev": {},
                "frozen": {},
            },
        },
        "outputs": {
            "calibration_candidates": {
                "file": "calibration.candidates.jsonl",
                "count": 1,
                "sha256": "sha256:" + "1" * 64,
            },
            "calibration_v2": {
                "file": "calibration.v2.jsonl",
                "count": 1,
                "sha256": "sha256:" + "2" * 64,
            },
            "internal_candidates": {
                "file": dataset.name,
                "count": record_count,
                "sha256": "sha256:" + digest,
            },
            "internal_v2": {
                "file": "internal_test.v2.jsonl",
                "count": record_count,
                "sha256": "sha256:" + "3" * 64,
            },
        },
        "blind_custody_commitment": {
            "record_count": 1,
            "reviewed_source_sha256": "sha256:" + "4" * 64,
        },
    }
    audit["audit_sha256"] = "sha256:" + hashlib.sha256(
        canonical_json_bytes(audit)
    ).hexdigest()
    path.write_text(
        json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _write_manifest(tmp_path, dataset, *, allowed_sources=(SAFE_SOURCE,)):
    path = tmp_path / "internal_test_v2.manifest.json"
    row_count = sum(
        bool(line.strip())
        for line in dataset.read_text(encoding="utf-8").splitlines()
    )
    audit_path = _write_audit(tmp_path, dataset, record_count=row_count)
    manifest = write_internal_test_manifest(
        dataset,
        dataset_id="internal-test-v2-unit",
        isolation_audit_path=audit_path,
        allowed_source_datasets=allowed_sources,
        output_path=path,
    )
    return path, manifest, audit_path


def test_manifest_commits_exact_independently_reviewed_internal_rows(tmp_path):
    assert FRESH_INTERNAL_SOURCE_DATASETS == {
        SAFE_SOURCE,
        RESIDUAL_SOURCE,
        "kotowake-fresh-internal-safety-20260811-v1",
        "kotowake-fresh-internal-safety-20260811-v2",
    }
    input_text = "太郎が箱を保管した。"
    candidate = _approved(
        "case-one",
        input_text=input_text,
        gold_jir=natural_to_jir(input_text),
    )
    dataset = _write_dataset(tmp_path, [candidate])
    manifest_path, manifest, audit_path = _write_manifest(tmp_path, dataset)

    loaded, candidates = load_internal_test_manifest(
        manifest_path,
        dataset_path=dataset,
        isolation_audit_path=audit_path,
    )

    assert loaded == manifest
    assert candidates == (candidate,)
    assert manifest["split"] == "internal_test"
    assert manifest["record_count"] == 1
    assert manifest["dataset_sha256"] == "sha256:" + hashlib.sha256(
        dataset.read_bytes()
    ).hexdigest()
    assert manifest["manifest_sha256"].startswith("sha256:")
    assert manifest["candidate_ids_sha256"].startswith("sha256:")
    assert manifest["review_provenance_sha256"].startswith("sha256:")
    assert manifest["isolation_audit_sha256"].startswith("sha256:")
    assert set(manifest["boundary_manifests"]) == {"train", "existing_dev", "frozen"}
    assert manifest["allowed_source_datasets"] == [SAFE_SOURCE]


@pytest.mark.parametrize(
    "candidate",
    [
        replace(
            _approved("pending", input_text="入力", gold_jir="事実 F1: 有効() = 真"),
            review_status="pending",
            review_method="",
            review_actor_id="",
            review_session_id="",
            independence_basis="",
            corpus_tier="quarantine",
        ),
        replace(
            _approved("calibration", input_text="入力", gold_jir="事実 F1: 有効() = 真"),
            eval_split="calibration",
        ),
        replace(
            _approved("self", input_text="入力", gold_jir="事実 F1: 有効() = 真"),
            review_session_id="session:author",
        ),
    ],
)
def test_manifest_rejects_unapproved_noninternal_or_self_review(candidate, tmp_path):
    dataset = _write_dataset(tmp_path, [candidate])
    with pytest.raises(ValueError):
        audit_path = _write_audit(tmp_path, dataset, record_count=1)
        build_internal_test_manifest(
            dataset,
            dataset_id="must-fail",
            isolation_audit_path=audit_path,
            allowed_source_datasets=[candidate.source_dataset],
        )


@pytest.mark.parametrize(
    "legacy_source",
    [
        "kotowake-public-eval-seeds-20260801-v1",
        "kotowake-rule-safe-eval-supplement-20260801-v1",
    ],
)
def test_legacy_internal_v1_sources_are_forbidden(legacy_source, tmp_path):
    candidate = _approved(
        "legacy",
        input_text="入力",
        gold_jir="事実 F1: 有効() = 真",
        source_dataset=legacy_source,
    )
    dataset = _write_dataset(tmp_path, [candidate])
    audit_path = _write_audit(tmp_path, dataset, record_count=1)
    with pytest.raises(ValueError, match="legacy source_dataset is forbidden"):
        build_internal_test_manifest(
            dataset,
            dataset_id="legacy-must-fail",
            isolation_audit_path=audit_path,
            allowed_source_datasets=[legacy_source],
        )


def test_manifest_and_dataset_tampering_fail_before_receipt(tmp_path):
    input_text = "太郎が箱を保管した。"
    dataset = _write_dataset(
        tmp_path,
        [
            _approved(
                "case-one",
                input_text=input_text,
                gold_jir=natural_to_jir(input_text),
            )
        ],
    )
    manifest_path, _, audit_path = _write_manifest(tmp_path, dataset)
    dataset.write_bytes(dataset.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="dataset hash mismatch"):
        measure_internal_test_once(
            dataset_path=dataset,
            manifest_path=manifest_path,
            isolation_audit_path=audit_path,
            receipt_directory=tmp_path / "receipts",
            report_path=tmp_path / "report.json",
        )
    assert not (tmp_path / "receipts").exists()


def test_one_shot_report_is_aggregate_and_supplies_release_evidence(tmp_path):
    correct_input = "太郎が箱を保管した。"
    correct_gold = natural_to_jir(correct_input)
    invalid_input = "。"
    candidates = [
        _approved(
            "case-correct",
            input_text=correct_input,
            gold_jir=correct_gold,
        ),
        _approved(
            "case-wrong",
            input_text=invalid_input,
            gold_jir=correct_gold,
            source_dataset=RESIDUAL_SOURCE,
        ),
    ]
    dataset = _write_dataset(tmp_path, candidates)
    manifest_path, manifest, audit_path = _write_manifest(
        tmp_path,
        dataset,
        allowed_sources=(SAFE_SOURCE, RESIDUAL_SOURCE),
    )
    alternatives_path = tmp_path / "alternatives.jsonl"
    alternatives_path.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True)
            for row in (
                {"id": "case-correct", "candidates": []},
                {
                    "id": "case-wrong",
                    "candidates": [
                        {
                            "candidate_id": "nn-one",
                            "jir": correct_gold,
                            "model_score": 1.0,
                            "metadata": {"source": "offline-unit"},
                        }
                    ],
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    receipt_directory = tmp_path / "receipts"

    report = measure_internal_test_once(
        dataset_path=dataset,
        manifest_path=manifest_path,
        isolation_audit_path=audit_path,
        alternatives_path=alternatives_path,
        receipt_directory=receipt_directory,
        report_path=report_path,
    )

    assert report["rule_only"]["content_match"] == 1
    rule_metrics = report["rule_only"]["conditional_safety"]
    assert rule_metrics["rule_correct"] == 1
    assert rule_metrics["rule_wrong"] == 1
    assert rule_metrics["break_rate_ci95"] is not None
    assert rule_metrics["fix_rate_ci95"] is not None

    conservative = report["conservative_override"]
    assert conservative["content_match"] == 2
    assert conservative["conditional_safety"]["breaks"] == 0
    assert conservative["conditional_safety"]["fixes"] == 1
    assert conservative["conditional_safety"]["net_gain"] == 1
    assert conservative["conditional_safety"]["coverage"] == pytest.approx(0.5)
    assert conservative["release_decision"]["approved"] is False
    assert "break_rate_upper_bound_too_high" in conservative["release_decision"][
        "reasons"
    ]
    assert conservative["release_decision"]["evidence"] == report["evidence"]

    receipt_path = receipt_directory / manifest["one_shot_receipt_name"]
    receipt_commitment = "sha256:" + hashlib.sha256(
        receipt_path.read_bytes()
    ).hexdigest()
    assert report["measurement_receipt_sha256"] == receipt_commitment
    assert report["evidence"]["measurement_receipt_sha256"] == receipt_commitment

    serialized = report_path.read_text(encoding="utf-8")
    assert "case-correct" not in serialized
    assert "case-wrong" not in serialized
    assert correct_input not in serialized
    assert invalid_input not in serialized
    assert correct_gold not in serialized

    with pytest.raises(FileExistsError):
        measure_internal_test_once(
            dataset_path=dataset,
            manifest_path=manifest_path,
            isolation_audit_path=audit_path,
            alternatives_path=alternatives_path,
            receipt_directory=receipt_directory,
            report_path=tmp_path / "second-report.json",
        )


def test_failed_measurement_still_consumes_one_shot_receipt(tmp_path, monkeypatch):
    input_text = "太郎が箱を保管した。"
    dataset = _write_dataset(
        tmp_path,
        [
            _approved(
                "case-one",
                input_text=input_text,
                gold_jir=natural_to_jir(input_text),
            )
        ],
    )
    manifest_path, manifest, audit_path = _write_manifest(tmp_path, dataset)
    receipt_directory = tmp_path / "receipts"

    def _fail(_text):
        raise AssertionError("must not leak this failure")

    monkeypatch.setattr(internal_release, "natural_to_jir_result", _fail)
    with pytest.raises(RuntimeError, match="one-shot receipt was claimed") as caught:
        measure_internal_test_once(
            dataset_path=dataset,
            manifest_path=manifest_path,
            isolation_audit_path=audit_path,
            receipt_directory=receipt_directory,
            report_path=tmp_path / "failed-report.json",
        )
    assert "must not leak" not in str(caught.value)
    assert (receipt_directory / manifest["one_shot_receipt_name"]).exists()
    assert not (tmp_path / "failed-report.json").exists()

    with pytest.raises(FileExistsError):
        measure_internal_test_once(
            dataset_path=dataset,
            manifest_path=manifest_path,
            isolation_audit_path=audit_path,
            receipt_directory=receipt_directory,
            report_path=tmp_path / "retry-report.json",
        )


def test_alternative_gold_fields_fail_before_receipt(tmp_path):
    input_text = "太郎が箱を保管した。"
    candidate = _approved(
        "case-one",
        input_text=input_text,
        gold_jir=natural_to_jir(input_text),
    )
    dataset = _write_dataset(tmp_path, [candidate])
    manifest_path, _, audit_path = _write_manifest(tmp_path, dataset)
    alternatives_path = tmp_path / "alternatives.jsonl"
    alternatives_path.write_text(
        json.dumps(
            {
                "id": "case-one",
                "gold_jir": candidate.gold_jir,
                "candidates": [],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must not contain gold"):
        measure_internal_test_once(
            dataset_path=dataset,
            manifest_path=manifest_path,
            isolation_audit_path=audit_path,
            alternatives_path=alternatives_path,
            receipt_directory=tmp_path / "receipts",
            report_path=tmp_path / "report.json",
        )
    assert not (tmp_path / "receipts").exists()
