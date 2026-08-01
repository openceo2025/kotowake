"""Evaluation-v2 semantic isolation, provenance, and review gates."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest

from kotowake.v2.eval_boundaries import (
    AUTHORING_SPEC_VERSION,
    BLIND_FROZEN_V2,
    CALIBRATION,
    EVALUATION_SPLITS,
    INTERNAL_TEST,
    REVIEW_RESPONSE_VERSION,
    EvaluationCandidate,
    apply_review_response,
    assess_internal_gate_capacity,
    assign_evaluation_splits,
    boundary_digest,
    build_boundary_manifest,
    candidates_from_spec,
    enforce_boundary_isolation,
    import_consumed_phase_a_seal,
)
from kotowake.v2.public_eval_seeds import (
    build_public_authoring_spec,
    build_public_authoring_spec_v1,
    build_residual_supplement_spec,
    build_rule_safe_supplement_spec,
)


def _jir(index: int = 1) -> str:
    return (
        f"事実 F1: 保管する(主体=担当{index}, 対象=箱{index}) = 真\n"
        f"質問 Q1: 保管する(主体=担当{index}, 対象=箱{index}) = ?"
    )


def _spec(count: int = 9) -> dict:
    return {
        "schema_version": AUTHORING_SPEC_VERSION,
        "spec_id": "unit-public-spec",
        "revision": "2026-08-01",
        "authoring_actor_id": "agent:author",
        "authoring_session_id": "session:author",
        "source_documents": ["docs/jir-format.md"],
        "cases": [
            {
                "source_example_id": f"case-{index}",
                "root_key": f"root-{index}",
                "input": f"担当{index}が箱{index}を保管した。保管したか。",
                "target_jir": _jir(index),
                "capability": "L0",
                "spec_reference": "docs/jir-format.md#文",
            }
            for index in range(1, count + 1)
        ],
    }


def _boundary(role: str, suffix: str):
    return build_boundary_manifest(
        [
            {
                "candidate_id": f"old-{role}-{suffix}",
                "input": f"既存入力{role}{suffix}",
                "root_example_id": f"old-root-{role}-{suffix}",
                "ast_family_id": f"fam-old-{role}-{suffix}",
            }
        ],
        role=role,
        dataset_id=f"dataset-{role}-{suffix}",
        source_sha256="a" * 64,
    )


def _approved(candidate: EvaluationCandidate, split: str) -> EvaluationCandidate:
    return replace(
        candidate,
        eval_split=split,
        review_status="approved",
        review_method="independent model review",
        review_actor_id="model:reviewer",
        review_session_id="session:reviewer",
        independence_basis="different model and session",
        review_confidence=0.99,
        corpus_tier="evaluation_only",
    )


def test_boundary_manifest_reports_axis_deduplication():
    manifest = build_boundary_manifest(
        [
            {
                "candidate_id": "a",
                "input": "同じ入力",
                "root_example_id": "r",
                "ast_family_id": "f",
            },
            {
                "candidate_id": "b",
                "input": "同じ入力",
                "root_example_id": "r",
                "ast_family_id": "f",
            },
        ],
        role="train",
        dataset_id="train-v1",
        source_sha256="a" * 64,
    )
    assert manifest.axis_unique_counts == {
        "candidate_id": 2,
        "normalized_input": 1,
        "root_example_id": 1,
        "ast_family_id": 1,
    }
    assert manifest.axis_duplicate_counts["normalized_input"] == 1
    assert manifest.validate() == ()
    assert "同じ入力" not in json.dumps(manifest.to_jsonable(), ensure_ascii=False)


def test_normalized_input_digest_matches_consumed_seal_scheme():
    import hashlib

    expected = hashlib.sha256("同じ 入力".encode("utf-8")).hexdigest()
    assert boundary_digest("normalized_input", "同じ　入力") == f"sha256:{expected}"


def test_import_consumed_phase_a_seal_without_dataset(tmp_path):
    normalized = "1" * 64
    seal = {
        "schema_version": "frozen-eval-seal.v1",
        "state": "consumed",
        "dataset_id": "phase-a",
        "dataset_sha256": "2" * 64,
        "record_count": 1,
        "boundary": {
            "candidate_id": ["legacy-1"],
            "root_example_id": ["legacy-1"],
            "ast_family_id": ["fam-legacy"],
            "normalized_input_sha256": [normalized],
        },
    }
    path = tmp_path / "seal.json"
    path.write_text(json.dumps(seal), encoding="utf-8")
    manifest = import_consumed_phase_a_seal(path)
    assert manifest.role == "frozen"
    assert manifest.record_count == 1
    assert manifest.digests["normalized_input"] == (f"sha256:{normalized}",)
    assert manifest.source_sha256 == "2" * 64


def test_public_spec_generation_is_deterministic_and_large_enough():
    first = candidates_from_spec(build_public_authoring_spec())
    second = candidates_from_spec(build_public_authoring_spec())
    assert len(first) == 2100
    assert [item.candidate_id for item in first] == [
        item.candidate_id for item in second
    ]
    assert len({item.root_example_id for item in first}) == 2100
    assert len({item.ast_family_id for item in first}) == 2100
    assert len({item.normalized_input for item in first}) == 2100
    assert all(item.review_status == "pending" for item in first)
    assert all(item.corpus_tier == "quarantine" for item in first)


def test_corrected_l3_gold_preserves_instrument_domain_condition():
    corrected = build_public_authoring_spec()
    legacy = build_public_authoring_spec_v1()
    corrected_l3 = next(
        item for item in corrected["cases"] if item["source_example_id"] == "pub-l3-001"
    )
    legacy_l3 = next(
        item for item in legacy["cases"] if item["source_example_id"] == "pub-l3-001"
    )
    assert "もし 器具(対象=?X) = 真 かつ 検査済み" in corrected_l3["target_jir"]
    assert "事実 D1: 器具(対象=検査器具001)" in corrected_l3["target_jir"]
    assert "もし 器具(対象=?X)" not in legacy_l3["target_jir"]
    assert corrected["spec_id"] != legacy["spec_id"]


def test_rule_safe_supplement_is_large_unique_and_nonnumeric():
    candidates = candidates_from_spec(build_rule_safe_supplement_spec())
    assert len(candidates) == 1200
    assert len({item.root_example_id for item in candidates}) == 1200
    assert len({item.ast_family_id for item in candidates}) == 1200
    assert all(not any(char.isdigit() for char in item.input) for item in candidates)
    from kotowake.evaluation.v2 import evaluate_jir_prediction
    from kotowake.nlp.converter import natural_to_jir

    assert all(
        evaluate_jir_prediction(item.gold_jir, natural_to_jir(item.input)).content_match
        for item in candidates
    )


def test_residual_supplement_is_unfiltered_balanced_and_unique():
    spec = build_residual_supplement_spec()
    candidates = candidates_from_spec(spec)
    assert spec["selection_contract"] == "no_converter_prefilter_before_split"
    assert len(candidates) == 300
    assert Counter(item.capability for item in candidates) == {
        f"L{level}": 50 for level in range(1, 7)
    }
    assert len({item.root_example_id for item in candidates}) == 300
    assert len({item.ast_family_id for item in candidates}) == 300
    assert len({item.normalized_input for item in candidates}) == 300


def test_duplicate_normalized_input_fails_closed():
    spec = _spec(2)
    spec["cases"][1]["input"] = spec["cases"][0]["input"]
    with pytest.raises(ValueError, match="normalized inputs"):
        candidates_from_spec(spec)


def test_three_way_split_is_connected_and_disjoint():
    spec = _spec(12)
    # The first two variants share a semantic root and must remain together.
    spec["cases"][1]["root_key"] = spec["cases"][0]["root_key"]
    candidates = assign_evaluation_splits(candidates_from_spec(spec))
    assert {item.eval_split for item in candidates} == set(EVALUATION_SPLITS)
    first = next(item for item in candidates if item.source_example_id == "case-1")
    second = next(item for item in candidates if item.source_example_id == "case-2")
    assert first.eval_split == second.eval_split
    for left_index, left in enumerate(EVALUATION_SPLITS):
        left_rows = [item for item in candidates if item.eval_split == left]
        for right in EVALUATION_SPLITS[left_index + 1 :]:
            right_rows = [item for item in candidates if item.eval_split == right]
            for key in (
                "candidate_id",
                "normalized_input",
                "root_example_id",
                "ast_family_id",
            ):
                assert {
                    item.boundary_values()[key] for item in left_rows
                }.isdisjoint({item.boundary_values()[key] for item in right_rows})


def test_isolation_requires_all_three_boundaries_and_detects_overlap():
    candidates = assign_evaluation_splits(candidates_from_spec(_spec()))
    manifests = [
        _boundary("train", "1"),
        _boundary("existing_dev", "1"),
        _boundary("frozen", "1"),
    ]
    assert enforce_boundary_isolation(candidates, manifests)["all_zero"] is True
    with pytest.raises(ValueError, match="missing boundary"):
        enforce_boundary_isolation(candidates, manifests[:2])

    first = candidates[0]
    colliding = build_boundary_manifest(
        [first.to_jsonable()],
        role="frozen",
        dataset_id="colliding-frozen",
        source_sha256="b" * 64,
    )
    with pytest.raises(ValueError, match="candidate boundary overlap"):
        enforce_boundary_isolation(candidates, manifests[:2] + [colliding])


def test_review_requires_different_session_complete_coverage_and_reject_reason():
    candidates = assign_evaluation_splits(candidates_from_spec(_spec(3)))
    response = {
        "schema_version": REVIEW_RESPONSE_VERSION,
        "reviewer": {
            "review_method": "independent model review",
            "review_actor_id": "model:other",
            "review_session_id": "session:other",
            "independence_basis": "different session",
        },
        "verdicts": [
            {
                "candidate_id": item.candidate_id,
                "verdict": "ACCEPT",
                "confidence": 0.9,
                "reason": "",
            }
            for item in candidates
        ],
    }
    reviewed = apply_review_response(candidates, response)
    assert all(item.review_status == "approved" for item in reviewed)
    assert all(item.corpus_tier == "evaluation_only" for item in reviewed)

    response["reviewer"]["review_session_id"] = "session:author"
    with pytest.raises(ValueError, match="self-review"):
        apply_review_response(candidates, response)

    response["reviewer"]["review_session_id"] = "session:other"
    response["verdicts"][0]["verdict"] = "REJECT"
    with pytest.raises(ValueError, match="requires a reason"):
        apply_review_response(candidates, response)


def test_review_confidence_range_is_enforced():
    candidate = candidates_from_spec(_spec(1))[0]
    invalid = replace(candidate, review_confidence=1.1)
    assert "review_confidence_out_of_range" in invalid.validate()


def test_internal_capacity_requires_299_rule_correct_and_rule_wrong():
    base = candidates_from_spec(_spec(1))[0]
    candidates = []
    predictions = {}
    for index in range(300):
        gold = _jir(index + 1000)
        candidate = _approved(
            replace(
                base,
                candidate_id=f"capacity-{index:03d}",
                source_example_id=f"capacity-{index:03d}",
                root_example_id=f"capacity-root-{index:03d}",
                ast_family_id=f"capacity-family-{index:03d}",
                gold_jir=gold,
                input=f"capacity input {index}",
            ),
            INTERNAL_TEST,
        )
        candidates.append(candidate)
        predictions[candidate.candidate_id] = gold if index < 299 else "invalid"
    report = assess_internal_gate_capacity(candidates, predictions)
    assert report["rule_correct"] == 299
    assert report["rule_wrong"] == 1
    assert report["eligible"] is True


def test_blind_split_is_not_internal_split():
    assert BLIND_FROZEN_V2 != INTERNAL_TEST
    assert CALIBRATION != INTERNAL_TEST
