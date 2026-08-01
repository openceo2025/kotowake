"""Exclusive materialization and blind-custody tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from kotowake.v2.eval_boundaries import (
    BLIND_FROZEN_V2,
    CALIBRATION,
    INTERNAL_TEST,
    EvaluationCandidate,
    build_boundary_manifest,
    canonical_json_bytes,
    sha256_file,
)
from kotowake.v2.eval_materialize import (
    load_materialization_audit,
    materialize_evaluation_sets,
)


def _candidate(index: int, split: str) -> EvaluationCandidate:
    return EvaluationCandidate(
        source_example_id=f"source-{index}",
        root_example_id=f"root-{index}",
        candidate_id=f"candidate-{index}",
        ast_family_id=f"family-{index}",
        input=f"担当者{chr(0x3040 + index)}が箱を保管した。",
        gold_jir=(
            f"事実 F1: 保管する(主体=担当者{chr(0x3040 + index)}, 対象=箱) = 真"
        ),
        capability="L0",
        spec_reference="docs/jir-format.md#fact",
        source_dataset="unit-materialization",
        source_split="public_spec_pool",
        eval_split=split,
        authoring_actor_id="agent:author",
        authoring_session_id="session:author",
        generated_at="2026-08-01",
        mechanical_checks={"ok": True, "failures": []},
        review_status="approved",
        review_method="independent model review",
        review_actor_id="model:reviewer",
        review_session_id="session:reviewer",
        independence_basis="different session",
        review_confidence=0.99,
        corpus_tier="evaluation_only",
    )


def _write_candidates(path: Path, candidates: list[EvaluationCandidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"".join(
            canonical_json_bytes(candidate.to_jsonable()) + b"\n"
            for candidate in candidates
        )
    )


def _boundaries():
    return [
        build_boundary_manifest(
            [
                {
                    "candidate_id": f"old-{role}",
                    "input": f"既存入力{role}",
                    "root_example_id": f"old-root-{role}",
                    "ast_family_id": f"old-family-{role}",
                }
            ],
            role=role,
            dataset_id=f"old-{role}",
            source_sha256="a" * 64,
        )
        for role in ("train", "existing_dev", "frozen")
    ]


def _sources(tmp_path: Path):
    # Deliberately repeat basenames in different directories.  Audit evidence
    # must remain a list and preserve both files, not a basename-keyed map.
    calibration_a = tmp_path / "a" / "reviewed.jsonl"
    calibration_b = tmp_path / "b" / "reviewed.jsonl"
    internal = tmp_path / "internal" / "reviewed.jsonl"
    blind = tmp_path / "blind" / "reviewed.jsonl"
    _write_candidates(calibration_a, [_candidate(1, CALIBRATION)])
    _write_candidates(calibration_b, [_candidate(2, CALIBRATION)])
    _write_candidates(internal, [_candidate(3, INTERNAL_TEST)])
    _write_candidates(blind, [_candidate(4, BLIND_FROZEN_V2)])
    return [calibration_a, calibration_b], [internal], [blind]


def _materialize(tmp_path: Path, output_name: str = "output"):
    calibration, internal, blind = _sources(tmp_path)
    paths = materialize_evaluation_sets(
        calibration_sources=list(reversed(calibration)),
        internal_sources=internal,
        blind_sources=blind,
        boundary_manifests=_boundaries(),
        output_directory=tmp_path / output_name,
        dataset_id="unit-eval-v2",
    )
    return paths, calibration, internal, blind


def test_materialization_is_deterministic_committed_and_withholds_blind(tmp_path):
    paths, calibration, internal, blind = _materialize(tmp_path, "first")
    audit = load_materialization_audit(paths.audit)

    assert audit["split_counts"] == {
        CALIBRATION: 2,
        INTERNAL_TEST: 1,
        BLIND_FROZEN_V2: 1,
    }
    assert len(audit["source_files"]) == 4
    assert [
        (item["role"], item["path"]) for item in audit["source_files"]
    ] == sorted(
        (item["role"], item["path"]) for item in audit["source_files"]
    )
    assert all(
        set(item) == {"role", "path", "sha256", "count"}
        for item in audit["source_files"]
    )
    assert audit["blind_custody_commitment"]["record_count"] == 1
    assert set(audit["blind_custody_commitment"]) == {
        "record_count",
        "reviewed_source_sha256",
    }
    assert audit["all_zero"] is True
    assert all(
        not any(pair.values()) for pair in audit["split_overlap"].values()
    )

    output_names = {item.name for item in paths.audit.parent.iterdir()}
    assert output_names == {
        "calibration.candidates.jsonl",
        "calibration.v2.jsonl",
        "internal_test.candidates.jsonl",
        "internal_test.v2.jsonl",
        "materialization-audit.json",
    }
    blind_gold = _candidate(4, BLIND_FROZEN_V2).gold_jir
    assert blind_gold not in paths.audit.read_text(encoding="utf-8")
    assert all(
        blind_gold not in path.read_text(encoding="utf-8")
        for path in paths.audit.parent.iterdir()
    )

    # Input order and destination name do not affect canonical artifacts or
    # the self-hashed audit.
    second = materialize_evaluation_sets(
        calibration_sources=calibration,
        internal_sources=internal,
        blind_sources=blind,
        boundary_manifests=list(reversed(_boundaries())),
        output_directory=tmp_path / "second",
        dataset_id="unit-eval-v2",
    )
    assert second.calibration_candidates.read_bytes() == (
        paths.calibration_candidates.read_bytes()
    )
    assert second.internal_v2.read_bytes() == paths.internal_v2.read_bytes()
    assert second.audit.read_bytes() == paths.audit.read_bytes()


def test_materialization_rejects_unapproved_wrong_split_and_duplicates(tmp_path):
    calibration = tmp_path / "calibration.jsonl"
    internal = tmp_path / "internal.jsonl"
    blind = tmp_path / "blind.jsonl"
    _write_candidates(calibration, [_candidate(1, CALIBRATION)])
    _write_candidates(internal, [_candidate(2, INTERNAL_TEST)])
    _write_candidates(blind, [_candidate(3, BLIND_FROZEN_V2)])

    pending = replace(
        _candidate(1, CALIBRATION),
        review_status="pending",
        corpus_tier="quarantine",
    )
    _write_candidates(calibration, [pending])
    with pytest.raises(ValueError, match="lacks independent approval"):
        materialize_evaluation_sets(
            calibration_sources=[calibration],
            internal_sources=[internal],
            blind_sources=[blind],
            boundary_manifests=_boundaries(),
            output_directory=tmp_path / "pending-output",
            dataset_id="unit",
        )

    _write_candidates(calibration, [_candidate(1, INTERNAL_TEST)])
    with pytest.raises(ValueError, match="wrong declared split"):
        materialize_evaluation_sets(
            calibration_sources=[calibration],
            internal_sources=[internal],
            blind_sources=[blind],
            boundary_manifests=_boundaries(),
            output_directory=tmp_path / "wrong-output",
            dataset_id="unit",
        )

    duplicate = replace(
        _candidate(3, BLIND_FROZEN_V2),
        candidate_id="unique-id",
        input=_candidate(2, INTERNAL_TEST).input,
    )
    _write_candidates(calibration, [_candidate(1, CALIBRATION)])
    _write_candidates(blind, [duplicate])
    with pytest.raises(ValueError, match="global evaluation duplicate axes"):
        materialize_evaluation_sets(
            calibration_sources=[calibration],
            internal_sources=[internal],
            blind_sources=[blind],
            boundary_manifests=_boundaries(),
            output_directory=tmp_path / "duplicate-output",
            dataset_id="unit",
        )


def test_materialization_is_exclusive_and_audit_tamper_is_detected(tmp_path):
    paths, calibration, internal, blind = _materialize(tmp_path, "immutable")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        materialize_evaluation_sets(
            calibration_sources=calibration,
            internal_sources=internal,
            blind_sources=blind,
            boundary_manifests=_boundaries(),
            output_directory=paths.audit.parent,
            dataset_id="unit-eval-v2",
        )

    tampered = json.loads(paths.audit.read_text(encoding="utf-8"))
    tampered["split_counts"][CALIBRATION] = 999
    paths.audit.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="commitment mismatch"):
        load_materialization_audit(paths.audit)


def test_materialization_rejects_active_boundary_overlap(tmp_path):
    calibration, internal, blind = _sources(tmp_path)
    first = _candidate(1, CALIBRATION)
    colliding = build_boundary_manifest(
        [first.to_jsonable()],
        role="train",
        dataset_id="colliding-train",
        source_sha256="b" * 64,
    )
    boundaries = _boundaries()
    boundaries[0] = colliding
    with pytest.raises(ValueError, match="candidate boundary overlap"):
        materialize_evaluation_sets(
            calibration_sources=calibration,
            internal_sources=internal,
            blind_sources=blind,
            boundary_manifests=boundaries,
            output_directory=tmp_path / "colliding-output",
            dataset_id="unit",
        )


def test_materialization_commits_lexical_relative_source_paths(
    tmp_path, monkeypatch
):
    calibration, internal, blind = _sources(tmp_path)
    monkeypatch.chdir(tmp_path)
    paths = materialize_evaluation_sets(
        calibration_sources=[
            calibration[0].relative_to(tmp_path),
            calibration[1].relative_to(tmp_path),
        ],
        internal_sources=[internal[0].relative_to(tmp_path)],
        blind_sources=[blind[0].relative_to(tmp_path)],
        boundary_manifests=_boundaries(),
        output_directory="relative-output",
        dataset_id="unit-relative",
    )
    audit = load_materialization_audit(paths.audit)
    non_blind_paths = {
        item["path"]
        for item in audit["source_files"]
        if item["role"] != BLIND_FROZEN_V2
    }
    assert all(not Path(path).is_absolute() for path in non_blind_paths)
    assert non_blind_paths == {
        "a/reviewed.jsonl",
        "b/reviewed.jsonl",
        "internal/reviewed.jsonl",
    }
    blind_source = next(
        item
        for item in audit["source_files"]
        if item["role"] == BLIND_FROZEN_V2
    )
    assert blind_source["path"].startswith(
        "custodian://blind-source/sha256-"
    )


def test_external_blind_source_path_is_replaced_by_opaque_commitment(tmp_path):
    calibration, internal, _ = _sources(tmp_path / "repository")
    external_blind = tmp_path / "external-custody" / "secret-blind-gold.jsonl"
    _write_candidates(external_blind, [_candidate(4, BLIND_FROZEN_V2)])

    paths = materialize_evaluation_sets(
        calibration_sources=calibration,
        internal_sources=internal,
        blind_sources=[external_blind.resolve()],
        boundary_manifests=_boundaries(),
        output_directory=tmp_path / "repository" / "durable",
        dataset_id="unit-external-custody",
    )
    audit_text = paths.audit.read_text(encoding="utf-8")
    audit = load_materialization_audit(paths.audit)
    blind_source = next(
        item
        for item in audit["source_files"]
        if item["role"] == BLIND_FROZEN_V2
    )
    source_hash = sha256_file(external_blind)

    assert str(external_blind.resolve()) not in audit_text
    assert external_blind.name not in audit_text
    assert blind_source == {
        "role": BLIND_FROZEN_V2,
        "path": f"custodian://blind-source/sha256-{source_hash}",
        "sha256": source_hash,
        "count": 1,
    }
    assert audit["blind_custody_commitment"] == {
        "record_count": 1,
        "reviewed_source_sha256": source_hash,
    }
