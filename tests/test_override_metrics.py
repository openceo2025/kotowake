import pytest

from kotowake.evaluation.override import (
    OverrideEvaluationCase,
    OverrideEvaluationEvidence,
    assess_override_release,
    binomial_wilson_interval,
    one_sided_zero_event_upper_bound,
    summarize_override_safety,
)


def _internal_evidence(**overrides) -> OverrideEvaluationEvidence:
    values = {
        "dataset_id": "eval-v2-internal-001",
        "split": "internal_test",
        "manifest_sha256": "sha256:" + "a" * 64,
        "measurement_receipt_sha256": "sha256:" + "b" * 64,
        "measurement_id": "measure-001",
    }
    values.update(overrides)
    return OverrideEvaluationEvidence(**values)


def test_metrics_separate_rule_correct_breaks_from_rule_wrong_fixes():
    metrics = summarize_override_safety(
        [
            OverrideEvaluationCase(True, True, False),
            OverrideEvaluationCase(True, True, True),
            OverrideEvaluationCase(True, False, True),
            OverrideEvaluationCase(False, True, True),
            OverrideEvaluationCase(False, False, False),
        ]
    )

    assert metrics.total == 5
    assert metrics.rule_correct == 3
    assert metrics.rule_wrong == 2
    assert metrics.overrides == 3
    assert metrics.breaks == 1
    assert metrics.fixes == 1
    assert metrics.break_rate == pytest.approx(1 / 3)
    assert metrics.break_rate_ci95 is not None
    assert metrics.break_rate_ci95[0] < metrics.break_rate < metrics.break_rate_ci95[1]
    assert metrics.fix_rate == pytest.approx(1 / 2)
    assert metrics.fix_rate_ci95 is not None
    assert metrics.fix_rate_ci95[0] < metrics.fix_rate < metrics.fix_rate_ci95[1]
    assert metrics.net_gain == 0
    assert metrics.net_gain_rate == 0.0
    assert metrics.coverage == pytest.approx(3 / 5)
    assert metrics.zero_break_upper_bound_95 is None


def test_zero_break_bound_quantifies_the_rule_correct_sample_only():
    metrics = summarize_override_safety(
        OverrideEvaluationCase(True, True, False) for _ in range(299)
    )

    assert metrics.break_rate == 0.0
    assert metrics.zero_break_upper_bound_95 is not None
    assert metrics.zero_break_upper_bound_95 < 0.01
    assert metrics.zero_break_upper_bound_95 == pytest.approx(
        1.0 - 0.05 ** (1.0 / 299)
    )


def test_release_gate_requires_zero_break_bound_and_positive_gain():
    metrics = summarize_override_safety(
        [OverrideEvaluationCase(True, True, False) for _ in range(299)]
        + [OverrideEvaluationCase(False, True, True)]
    )

    decision = assess_override_release(metrics, evidence=_internal_evidence())

    assert decision.approved
    assert decision.reasons == ()


def test_release_gate_rejects_underpowered_zero_break_result():
    metrics = summarize_override_safety(
        [OverrideEvaluationCase(True, True, False) for _ in range(29)]
        + [OverrideEvaluationCase(False, True, True)]
    )

    decision = assess_override_release(metrics, evidence=_internal_evidence())

    assert not decision.approved
    assert "break_rate_upper_bound_too_high" in decision.reasons


def test_release_gate_rejects_missing_or_calibration_evidence():
    metrics = summarize_override_safety(
        [OverrideEvaluationCase(True, True, False) for _ in range(299)]
        + [OverrideEvaluationCase(False, True, True)]
    )

    missing = assess_override_release(metrics)
    calibration = assess_override_release(
        metrics,
        evidence=_internal_evidence(split="calibration"),
    )

    assert not missing.approved
    assert "missing_internal_test_evidence" in missing.reasons
    assert not calibration.approved
    assert "evidence:split_is_not_internal_test" in calibration.reasons


def test_empty_input_has_explicit_zero_rates_but_no_statistical_bound():
    metrics = summarize_override_safety([])

    assert metrics.break_rate == 0.0
    assert metrics.break_rate_ci95 is None
    assert metrics.fix_rate == 0.0
    assert metrics.fix_rate_ci95 is None
    assert metrics.net_gain_rate == 0.0
    assert metrics.coverage == 0.0
    assert metrics.zero_break_upper_bound_95 is None


def test_non_override_cannot_change_correctness():
    with pytest.raises(ValueError, match="override_applied is false"):
        OverrideEvaluationCase(True, False, False)


@pytest.mark.parametrize("trials", [0, -1])
def test_zero_event_bound_requires_positive_trials(trials):
    with pytest.raises(ValueError, match="positive"):
        one_sided_zero_event_upper_bound(trials)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.1])
def test_zero_event_bound_requires_a_probability(confidence):
    with pytest.raises(ValueError, match="between 0 and 1"):
        one_sided_zero_event_upper_bound(10, confidence=confidence)


def test_wilson_interval_validates_counts_and_contains_observed_rate():
    low, high = binomial_wilson_interval(3, 10)
    assert low < 0.3 < high
    with pytest.raises(ValueError, match="between zero and trials"):
        binomial_wilson_interval(11, 10)
