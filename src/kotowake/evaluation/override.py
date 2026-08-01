"""Conditional safety metrics for rule-to-NN overrides.

Aggregate content-match alone hides the two operationally different outcomes:
breaking a rule-layer success and repairing a rule-layer failure.  This module
reports them on their proper denominators and quantifies how weak a zero-break
claim is when few rule-correct examples were observed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Iterable


_SHA256_COMMITMENT = re.compile(r"^sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class OverrideEvaluationCase:
    """One baseline/selected comparison.

    If no override was applied, correctness must be unchanged.  Enforcing this
    invariant prevents unrelated downstream changes from being misreported as
    override behavior.
    """

    rule_correct: bool
    selected_correct: bool
    override_applied: bool

    def __post_init__(self) -> None:
        if not self.override_applied and self.rule_correct != self.selected_correct:
            raise ValueError(
                "correctness changed even though override_applied is false"
            )


@dataclass(frozen=True)
class OverrideSafetyMetrics:
    total: int
    rule_correct: int
    rule_wrong: int
    overrides: int
    breaks: int
    fixes: int
    break_rate: float
    break_rate_ci95: tuple[float, float] | None
    fix_rate: float
    fix_rate_ci95: tuple[float, float] | None
    net_gain: int
    net_gain_rate: float
    coverage: float
    zero_break_upper_bound_95: float | None

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "rule_correct": self.rule_correct,
            "rule_wrong": self.rule_wrong,
            "overrides": self.overrides,
            "breaks": self.breaks,
            "fixes": self.fixes,
            "break_rate": self.break_rate,
            "break_rate_ci95": list(self.break_rate_ci95) if self.break_rate_ci95 else None,
            "fix_rate": self.fix_rate,
            "fix_rate_ci95": list(self.fix_rate_ci95) if self.fix_rate_ci95 else None,
            "net_gain": self.net_gain,
            "net_gain_rate": self.net_gain_rate,
            "coverage": self.coverage,
            "zero_break_upper_bound_95": self.zero_break_upper_bound_95,
        }


def summarize_override_safety(
    cases: Iterable[OverrideEvaluationCase],
) -> OverrideSafetyMetrics:
    """Calculate conditional break/fix metrics for an override experiment."""

    items = tuple(cases)
    total = len(items)
    rule_correct = sum(case.rule_correct for case in items)
    rule_wrong = total - rule_correct
    overrides = sum(case.override_applied for case in items)
    breaks = sum(
        case.rule_correct and not case.selected_correct for case in items
    )
    fixes = sum(
        not case.rule_correct and case.selected_correct for case in items
    )
    net_gain = fixes - breaks

    return OverrideSafetyMetrics(
        total=total,
        rule_correct=rule_correct,
        rule_wrong=rule_wrong,
        overrides=overrides,
        breaks=breaks,
        fixes=fixes,
        break_rate=breaks / rule_correct if rule_correct else 0.0,
        break_rate_ci95=(
            binomial_wilson_interval(breaks, rule_correct)
            if rule_correct
            else None
        ),
        fix_rate=fixes / rule_wrong if rule_wrong else 0.0,
        fix_rate_ci95=(
            binomial_wilson_interval(fixes, rule_wrong)
            if rule_wrong
            else None
        ),
        net_gain=net_gain,
        net_gain_rate=net_gain / total if total else 0.0,
        coverage=overrides / total if total else 0.0,
        zero_break_upper_bound_95=(
            one_sided_zero_event_upper_bound(rule_correct)
            if breaks == 0 and rule_correct
            else None
        ),
    )


def binomial_wilson_interval(
    events: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Two-sided Wilson score interval for a conditional event rate."""

    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= events <= trials:
        raise ValueError("events must be between zero and trials")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    observed = events / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (observed + z2 / (2.0 * trials)) / denominator
    radius = (
        z
        * (
            observed * (1.0 - observed) / trials
            + z2 / (4.0 * trials * trials)
        )
        ** 0.5
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


@dataclass(frozen=True)
class OverrideReleaseDecision:
    """Fail-closed release decision from an untouched internal-test summary."""

    approved: bool
    reasons: tuple[str, ...]
    max_break_rate: float
    require_positive_net_gain: bool
    evidence: dict[str, Any] | None = None

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reasons": list(self.reasons),
            "max_break_rate": self.max_break_rate,
            "require_positive_net_gain": self.require_positive_net_gain,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class OverrideEvaluationEvidence:
    """Provenance proving that metrics came from an untouched internal test."""

    dataset_id: str
    split: str
    manifest_sha256: str
    measurement_receipt_sha256: str
    measurement_id: str

    def validate(self) -> tuple[str, ...]:
        problems: list[str] = []
        if not self.dataset_id.strip():
            problems.append("missing_dataset_id")
        if self.split != "internal_test":
            problems.append("split_is_not_internal_test")
        if not _SHA256_COMMITMENT.fullmatch(self.manifest_sha256):
            problems.append("invalid_manifest_commitment")
        if not _SHA256_COMMITMENT.fullmatch(self.measurement_receipt_sha256):
            problems.append("invalid_measurement_receipt_commitment")
        if not self.measurement_id.strip():
            problems.append("missing_measurement_id")
        return tuple(problems)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "split": self.split,
            "manifest_sha256": self.manifest_sha256,
            "measurement_receipt_sha256": self.measurement_receipt_sha256,
            "measurement_id": self.measurement_id,
        }


def assess_override_release(
    metrics: OverrideSafetyMetrics,
    *,
    evidence: OverrideEvaluationEvidence | None = None,
    max_break_rate: float = 0.01,
    require_positive_net_gain: bool = True,
) -> OverrideReleaseDecision:
    """Approve only evidence that bounds break risk and demonstrates utility.

    This gate is intended for an untouched internal test, not calibration data.
    Observing zero breaks is insufficient by itself: its exact one-sided upper
    confidence bound must also fit within ``max_break_rate``.
    """

    if not 0.0 < max_break_rate < 1.0:
        raise ValueError("max_break_rate must be between 0 and 1")
    reasons: list[str] = []
    if evidence is None:
        reasons.append("missing_internal_test_evidence")
    else:
        reasons.extend(f"evidence:{problem}" for problem in evidence.validate())
    if metrics.rule_correct == 0:
        reasons.append("no_rule_correct_examples")
    if metrics.breaks:
        reasons.append("observed_breaks")
    upper = metrics.zero_break_upper_bound_95
    if upper is None or upper > max_break_rate:
        reasons.append("break_rate_upper_bound_too_high")
    if metrics.overrides == 0:
        reasons.append("no_overrides_observed")
    if metrics.rule_wrong == 0:
        reasons.append("no_rule_wrong_examples")
    if require_positive_net_gain and metrics.net_gain <= 0:
        reasons.append("no_positive_net_gain")
    return OverrideReleaseDecision(
        approved=not reasons,
        reasons=tuple(reasons),
        max_break_rate=max_break_rate,
        require_positive_net_gain=require_positive_net_gain,
        evidence=evidence.to_jsonable() if evidence is not None else None,
    )


def one_sided_zero_event_upper_bound(
    trials: int,
    *,
    confidence: float = 0.95,
) -> float:
    """Exact one-sided binomial upper bound after observing zero events.

    For ``n`` independent trials and zero observed breaks, the Clopper-Pearson
    upper endpoint is ``1 - (1-confidence) ** (1/n)``.  At 95% confidence,
    299 rule-correct examples with zero breaks put the bound below 1%.
    """

    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return 1.0 - (1.0 - confidence) ** (1.0 / trials)
