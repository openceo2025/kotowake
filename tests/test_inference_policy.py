import pytest

from kotowake.models.repair import RepairProposal, build_inference_candidates
from kotowake.v2.inference_policy import (
    CONSERVATIVE_OVERRIDE_POLICY,
    DEFAULT_PRODUCTION_POLICY,
    InferenceMode,
    InferencePolicy,
    OverrideGateReason,
    apply_inference_policy,
    rank_candidate_set_for_inference,
)
from kotowake.v2.ranker import Candidate, CandidateSet


RULE_JIR = "事実 F1: 通す(主体=前田, 対象=安全管理票) = 真"
REPAIRED_JIR = "事実 F1: 確認する(主体=前田, 対象=安全管理票) = 真"
UNKNOWN_JIR = "事実 F1: 通す(主体=前田, 対象=安全管理票) = 不明"
UNKNOWN_QUERY_JIR = "質問 Q1: 通す(主体=前田, 対象=安全管理票) = ?"


def _candidate_set(
    rule: Candidate,
    neural: Candidate | None = None,
    *,
    expected_jir: str = "",
) -> CandidateSet:
    candidates = (rule,) if neural is None else (rule, neural)
    return CandidateSet("case", "前田が安全管理票を確認した。", candidates, expected_jir)


def _rule(jir: str = RULE_JIR, **metadata) -> Candidate:
    return Candidate("rule", jir, model_score=None, metadata=metadata)


def _neural(score: float = 1.0) -> Candidate:
    return Candidate("rule+repair", REPAIRED_JIR, model_score=score)


def test_production_policy_defaults_to_rule_only():
    assert DEFAULT_PRODUCTION_POLICY.mode is InferenceMode.RULE_ONLY
    result = rank_candidate_set_for_inference(
        _candidate_set(_rule(), _neural(score=1_000_000.0))
    )

    assert result.best.candidate_id == "rule"
    assert not result.gate.override_allowed
    assert not result.override_applied
    assert result.gate.reason is OverrideGateReason.RULE_ONLY_POLICY
    assert [c.candidate_id for c in result.gate.candidate_set.candidates] == ["rule"]


def test_conservative_policy_protects_a_valid_rule_from_any_nn_score():
    result = rank_candidate_set_for_inference(
        _candidate_set(_rule(), _neural(score=1_000_000.0)),
        policy=CONSERVATIVE_OVERRIDE_POLICY,
    )

    assert result.best.candidate_id == "rule"
    assert result.gate.reason is OverrideGateReason.RULE_PROTECTED
    assert not result.gate.override_allowed


@pytest.mark.parametrize(
    ("rule", "reason"),
    [
        (_rule(""), OverrideGateReason.RULE_EMPTY),
        (_rule("事実 F1: (((壊れた"), OverrideGateReason.RULE_INVALID),
        (_rule(UNKNOWN_JIR), OverrideGateReason.RULE_UNKNOWN),
        (_rule(UNKNOWN_QUERY_JIR), OverrideGateReason.RULE_UNKNOWN),
        (
            _rule(rule_low_confidence=True),
            OverrideGateReason.RULE_EXPLICITLY_LOW_CONFIDENCE,
        ),
    ],
)
def test_conservative_policy_opens_only_for_rule_side_evidence(rule, reason):
    decision = apply_inference_policy(
        _candidate_set(rule, _neural()),
        policy=CONSERVATIVE_OVERRIDE_POLICY,
    )

    assert decision.override_allowed
    assert decision.reason is reason
    assert [c.candidate_id for c in decision.candidate_set.candidates] == [
        "rule",
        "rule+repair",
    ]


def test_nn_score_is_not_read_as_rule_low_confidence():
    rule = Candidate("rule", RULE_JIR, model_score=-1_000_000.0)
    decision = apply_inference_policy(
        _candidate_set(rule, _neural(score=1_000_000.0)),
        policy=CONSERVATIVE_OVERRIDE_POLICY,
    )

    assert not decision.rule.explicit_low_confidence
    assert not decision.override_allowed
    assert decision.reason is OverrideGateReason.RULE_PROTECTED


def test_open_gate_strips_legacy_rule_score_before_ranking():
    rule = Candidate(
        "rule",
        RULE_JIR,
        model_score=1_000_000.0,
        metadata={"rule_low_confidence": True},
    )
    result = rank_candidate_set_for_inference(
        _candidate_set(rule, _neural(score=1.0)),
        policy=CONSERVATIVE_OVERRIDE_POLICY,
    )

    assert result.gate.candidate_set.candidates[0].model_score is None
    assert result.best.candidate_id == "rule+repair"
    assert result.override_applied


@pytest.mark.parametrize(
    "candidate,reason",
    [
        (Candidate("bad", "事実 F1: (((壊れた", model_score=1.0), "invalid_candidate"),
        (Candidate("bad", REPAIRED_JIR, model_score=float("nan")), "non_finite_model_score"),
        (Candidate("bad", REPAIRED_JIR, model_score=1_000_000.0), "model_score_out_of_range"),
        (Candidate("bad", REPAIRED_JIR, model_score=None), "missing_model_score"),
        (Candidate("bad", UNKNOWN_JIR, model_score=1.0), "unknown_candidate"),
    ],
)
def test_open_gate_rejects_unsafe_neural_candidates(candidate, reason):
    result = rank_candidate_set_for_inference(
        _candidate_set(
            _rule(rule_low_confidence=True),
            candidate,
        ),
        policy=CONSERVATIVE_OVERRIDE_POLICY,
    )

    assert result.best.candidate_id == "rule"
    assert not result.override_applied
    assert result.gate.rejected_candidates[0]["candidate_id"] == "bad"
    assert reason in result.gate.rejected_candidates[0]["reasons"]


def test_low_confidence_marker_must_be_the_boolean_true():
    decision = apply_inference_policy(
        _candidate_set(_rule(rule_low_confidence="true"), _neural()),
        policy=CONSERVATIVE_OVERRIDE_POLICY,
    )

    assert not decision.rule.explicit_low_confidence
    assert not decision.override_allowed


def test_rule_only_stays_closed_even_if_the_rule_is_invalid():
    decision = apply_inference_policy(
        _candidate_set(_rule(""), _neural()),
        policy=DEFAULT_PRODUCTION_POLICY,
    )

    assert not decision.override_allowed
    assert decision.reason is OverrideGateReason.RULE_ONLY_POLICY


def test_production_boundary_rejects_expected_jir():
    with pytest.raises(ValueError, match="does not accept expected_jir"):
        apply_inference_policy(
            _candidate_set(_rule(), expected_jir=REPAIRED_JIR)
        )


def test_policy_rejects_unknown_modes():
    with pytest.raises(ValueError):
        InferencePolicy("score_wins")


def test_repair_builder_separates_rule_status_from_nn_score():
    candidates = build_inference_candidates(
        RULE_JIR,
        [RepairProposal("通す", "確認する", 0.99)],
        explicit_rule_low_confidence=True,
    )

    assert candidates[0].candidate_id == "rule"
    assert candidates[0].model_score is None
    assert candidates[0].metadata["rule_low_confidence"] is True
    assert candidates[1].candidate_id == "rule+repair"
    assert candidates[1].model_score == 0.99
