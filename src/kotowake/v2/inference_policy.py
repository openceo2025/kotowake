"""Production policy for choosing between the rule layer and NN candidates.

The generic ranker is intentionally able to compare arbitrary candidates.  A
production inference path needs a stricter boundary: a high NN score alone must
never authorize replacing a valid rule-layer result.  This module implements
that boundary before candidates reach the ranker.

The default production policy is ``rule_only``.  The opt-in conservative policy
opens the override gate only when the rule candidate itself is empty, invalid,
semantically unknown, or explicitly marked low-confidence by the rule layer.
The NN candidate's score is used only to rank candidates *after* that gate has
opened; it is never evidence that the rule candidate is low-confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..logic.truth_values import TruthValue
from .pipeline import run_jir_pipeline
from .ranker import Candidate, CandidateSet, RankingResult, rank_candidate_set


class InferenceMode(str, Enum):
    """Supported production selection modes."""

    RULE_ONLY = "rule_only"
    CONSERVATIVE_OVERRIDE = "conservative_override"


class OverrideGateReason(str, Enum):
    """Auditable reason for keeping closed or opening the override gate."""

    RULE_ONLY_POLICY = "rule_only_policy"
    RULE_PROTECTED = "rule_protected"
    RULE_EMPTY = "rule_empty"
    RULE_INVALID = "rule_invalid"
    RULE_UNKNOWN = "rule_unknown"
    RULE_EXPLICITLY_LOW_CONFIDENCE = "rule_explicitly_low_confidence"


@dataclass(frozen=True)
class InferencePolicy:
    """Configuration for production candidate selection.

    ``rule_only`` is deliberately the dataclass default, so constructing a
    policy without arguments cannot enable an NN override accidentally.
    """

    mode: InferenceMode = InferenceMode.RULE_ONLY

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", InferenceMode(self.mode))


DEFAULT_PRODUCTION_POLICY = InferencePolicy()
CONSERVATIVE_OVERRIDE_POLICY = InferencePolicy(
    mode=InferenceMode.CONSERVATIVE_OVERRIDE
)


@dataclass(frozen=True)
class RuleCandidateAssessment:
    """Facts about the rule candidate used by the gate.

    ``explicit_low_confidence`` comes only from the rule candidate's metadata.
    In particular, ``Candidate.model_score`` is intentionally absent here.
    """

    empty: bool
    parse_ok: bool
    valid_ok: bool
    grounded: bool
    unknown_only: bool
    explicit_low_confidence: bool
    errors: tuple[str, ...] = ()

    @property
    def invalid(self) -> bool:
        return not (self.parse_ok and self.valid_ok and self.grounded)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "empty": self.empty,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "grounded": self.grounded,
            "unknown_only": self.unknown_only,
            "explicit_low_confidence": self.explicit_low_confidence,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class OverrideGateDecision:
    """Candidate set admitted by the production gate."""

    policy: InferencePolicy
    rule_candidate_id: str
    override_allowed: bool
    reason: OverrideGateReason
    rule: RuleCandidateAssessment
    candidate_set: CandidateSet
    rejected_candidates: tuple[dict[str, Any], ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "mode": self.policy.mode.value,
            "rule_candidate_id": self.rule_candidate_id,
            "override_allowed": self.override_allowed,
            "reason": self.reason.value,
            "rule": self.rule.to_jsonable(),
            "admitted_candidate_ids": [
                candidate.candidate_id for candidate in self.candidate_set.candidates
            ],
            "rejected_candidates": [dict(item) for item in self.rejected_candidates],
        }


@dataclass(frozen=True)
class PolicyRankingResult:
    """Ranker output paired with the gate decision that authorized it."""

    gate: OverrideGateDecision
    ranking: RankingResult

    @property
    def best(self):
        return self.ranking.best

    @property
    def override_applied(self) -> bool:
        best = self.best
        return best is not None and best.candidate_id != self.gate.rule_candidate_id

    def to_jsonable(self, *, top_k: int | None = None) -> dict[str, Any]:
        return {
            "gate": self.gate.to_jsonable(),
            "override_applied": self.override_applied,
            "ranking": self.ranking.to_jsonable(top_k=top_k),
        }


def assess_rule_candidate(candidate: Candidate) -> RuleCandidateAssessment:
    """Inspect only rule-layer evidence; never use an NN/model score."""

    explicit_low_confidence = candidate.metadata.get("rule_low_confidence") is True
    if not candidate.jir.strip():
        return RuleCandidateAssessment(
            empty=True,
            parse_ok=False,
            valid_ok=False,
            grounded=False,
            unknown_only=False,
            explicit_low_confidence=explicit_low_confidence,
            errors=("empty rule candidate",),
        )

    try:
        result = run_jir_pipeline(candidate.jir)
    except Exception as exc:
        return RuleCandidateAssessment(
            empty=False,
            parse_ok=False,
            valid_ok=False,
            grounded=False,
            unknown_only=False,
            explicit_low_confidence=explicit_low_confidence,
            errors=(str(exc),),
        )

    ast = result.ast
    statement_count = sum(
        len(items)
        for items in (
            ast.facts,
            ast.rules,
            ast.priorities,
            ast.queries,
            ast.quantified_queries,
            ast.focuses,
            ast.closed_worlds,
        )
    )
    values = [fact.literal.value for fact in ast.facts]
    for rule in ast.rules:
        values.extend(condition.value for condition in rule.conditions)
        values.append(rule.conclusion.value)
    values.extend(focus.literal.value for focus in ast.focuses)

    query_values = [
        TruthValue.from_text(str(query.get("value", "")))
        for query in result.logic_result.queries
    ]
    # When the candidate contains queries, their executed results are the rule
    # layer's actual output. A query-only document therefore opens the gate if
    # every answer is unknown. Without queries, fall back to explicit literal
    # values in the parsed candidate.
    unknown_only = (
        all(value is TruthValue.UNKNOWN for value in query_values)
        if query_values
        else bool(values) and all(value is TruthValue.UNKNOWN for value in values)
    )
    errors = tuple(result.validation_errors) + tuple(result.grounding_errors)
    return RuleCandidateAssessment(
        empty=statement_count == 0,
        parse_ok=result.parse_ok,
        valid_ok=result.valid_ok,
        grounded=result.grounded,
        unknown_only=unknown_only,
        explicit_low_confidence=explicit_low_confidence,
        errors=errors,
    )


def apply_inference_policy(
    candidate_set: CandidateSet,
    *,
    policy: InferencePolicy = DEFAULT_PRODUCTION_POLICY,
    rule_candidate_id: str = "rule",
) -> OverrideGateDecision:
    """Filter an inference-time candidate set before deterministic ranking.

    Gold/expected JIR is rejected at this boundary.  Evaluation code may use the
    generic ranker directly, but production selection must not have a route by
    which expected output influences the gate or ranking.
    """

    if candidate_set.expected_jir:
        raise ValueError("production inference policy does not accept expected_jir")

    matches = [
        candidate
        for candidate in candidate_set.candidates
        if candidate.candidate_id == rule_candidate_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one rule candidate {rule_candidate_id!r}, got {len(matches)}"
        )

    rule_candidate = matches[0]
    assessment = assess_rule_candidate(rule_candidate)
    reason = _gate_reason(policy, assessment)
    override_allowed = reason in {
        OverrideGateReason.RULE_EMPTY,
        OverrideGateReason.RULE_INVALID,
        OverrideGateReason.RULE_UNKNOWN,
        OverrideGateReason.RULE_EXPLICITLY_LOW_CONFIDENCE,
    }

    # A score on a rule candidate is not a model confidence and must not take
    # part in production ranking.  Strip it even when a legacy experiment
    # candidate is passed to this boundary.
    admitted_rule = Candidate(
        candidate_id=rule_candidate.candidate_id,
        jir=rule_candidate.jir,
        model_score=None,
        metadata=dict(rule_candidate.metadata),
    )
    rejected_candidates: list[dict[str, Any]] = []
    if override_allowed:
        # Keep the rule candidate first so ranker tie-breaking remains stable.
        admitted_alternatives: list[Candidate] = []
        seen_ids = {rule_candidate_id}
        for candidate in candidate_set.candidates:
            if candidate.candidate_id == rule_candidate_id:
                continue
            problems = list(_alternative_candidate_problems(candidate))
            if candidate.candidate_id in seen_ids:
                problems.append("duplicate_candidate_id")
            seen_ids.add(candidate.candidate_id)
            if problems:
                rejected_candidates.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "reasons": sorted(set(problems)),
                    }
                )
            else:
                admitted_alternatives.append(candidate)
        admitted = (admitted_rule,) + tuple(admitted_alternatives)
    else:
        admitted = (admitted_rule,)

    gated = CandidateSet(
        example_id=candidate_set.example_id,
        input=candidate_set.input,
        candidates=admitted,
        expected_jir="",
    )
    return OverrideGateDecision(
        policy=policy,
        rule_candidate_id=rule_candidate_id,
        override_allowed=override_allowed,
        reason=reason,
        rule=assessment,
        candidate_set=gated,
        rejected_candidates=tuple(rejected_candidates),
    )


def rank_candidate_set_for_inference(
    candidate_set: CandidateSet,
    *,
    policy: InferencePolicy = DEFAULT_PRODUCTION_POLICY,
    rule_candidate_id: str = "rule",
) -> PolicyRankingResult:
    """Apply the production gate, then use the existing deterministic ranker."""

    gate = apply_inference_policy(
        candidate_set,
        policy=policy,
        rule_candidate_id=rule_candidate_id,
    )
    return PolicyRankingResult(gate=gate, ranking=rank_candidate_set(gate.candidate_set))


def _gate_reason(
    policy: InferencePolicy,
    assessment: RuleCandidateAssessment,
) -> OverrideGateReason:
    if policy.mode is InferenceMode.RULE_ONLY:
        return OverrideGateReason.RULE_ONLY_POLICY
    if assessment.empty:
        return OverrideGateReason.RULE_EMPTY
    if assessment.invalid:
        return OverrideGateReason.RULE_INVALID
    if assessment.unknown_only:
        return OverrideGateReason.RULE_UNKNOWN
    if assessment.explicit_low_confidence:
        return OverrideGateReason.RULE_EXPLICITLY_LOW_CONFIDENCE
    return OverrideGateReason.RULE_PROTECTED


def _alternative_candidate_problems(candidate: Candidate) -> tuple[str, ...]:
    """Fail-closed validation for a non-rule candidate after the gate opens."""

    problems: list[str] = []
    if not candidate.candidate_id.strip():
        problems.append("missing_candidate_id")
    score = candidate.model_score
    if score is None:
        problems.append("missing_model_score")
    else:
        try:
            numeric_score = float(score)
        except (TypeError, ValueError):
            problems.append("non_numeric_model_score")
        else:
            if isinstance(score, bool) or not math.isfinite(numeric_score):
                problems.append("non_finite_model_score")
            elif not 0.0 <= numeric_score <= 1.0:
                problems.append("model_score_out_of_range")

    assessment = assess_rule_candidate(candidate)
    if assessment.empty:
        problems.append("empty_candidate")
    if assessment.invalid:
        problems.append("invalid_candidate")
    if assessment.unknown_only:
        problems.append("unknown_candidate")
    return tuple(problems)
