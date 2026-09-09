"""Combine separately normalized M1 answers under injected interpretation mass.

No parsing, source fusion, candidate search, or probability calibration occurs
here. Input graphs and their correspondence to one question are caller claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import math

from ..core import (
    AssignmentValue, EvidenceState, FactorGraph, FactorUse, InferenceResult,
    NoConsistentAssignment, NumericalInferenceError, Query, SortId,
    StateSpaceTooLarge, TruthQuery, UnknownQuery, ValueQuery, infer_exact,
)


SUM_TOLERANCE = 1e-12  # Numerical accounting only; never an answer threshold.


def _identifier(value: str) -> None:
    if type(value) is not str:
        raise TypeError("identifier must be str")
    if not value or value != value.strip():
        raise ValueError("identifier must be non-empty and already trimmed")


def _positive_int(value: int) -> None:
    if type(value) is not int:
        raise TypeError("budget must be int, not bool")
    if value <= 0:
        raise ValueError("budget must be positive")


@dataclass(frozen=True, slots=True)
class Interpretation:
    candidate_id: str
    graph: FactorGraph
    query: Query
    weight: Fraction

    def __post_init__(self) -> None:
        _identifier(self.candidate_id)
        if not isinstance(self.graph, FactorGraph):
            raise TypeError("graph must be FactorGraph")
        if not isinstance(self.query, (TruthQuery, ValueQuery)):
            raise TypeError("query must be TruthQuery or ValueQuery")
        if type(self.weight) is not Fraction:
            raise TypeError("weight must be an explicit Fraction")
        if not 0 < self.weight <= 1 or float(self.weight) == 0.0:
            raise ValueError("weight must be positive, at most one, and float-representable")


def _answer_space(query: Query) -> tuple[SortId | None, tuple[AssignmentValue, ...]]:
    if isinstance(query, ValueQuery):
        return query.variable.sort, tuple(sorted(query.variable.domain, key=lambda v: v.value))
    return None, tuple(EvidenceState)


@dataclass(frozen=True, slots=True)
class AnswerBatch:
    question_id: str
    candidates: tuple[Interpretation, ...]
    search_complete: bool

    def __post_init__(self) -> None:
        _identifier(self.question_id)
        if type(self.search_complete) is not bool:
            raise TypeError("search_complete must be bool")
        if type(self.candidates) is not tuple:
            raise TypeError("candidates must be a tuple")
        if not self.candidates:
            raise ValueError("candidates must not be empty")
        if any(not isinstance(c, Interpretation) for c in self.candidates):
            raise TypeError("candidates must contain Interpretation values")
        ids = tuple(c.candidate_id for c in self.candidates)
        if len(set(ids)) != len(ids):
            raise ValueError("candidate IDs must be unique")
        total = sum((c.weight for c in self.candidates), Fraction(0))
        if total > 1 or (self.search_complete and total != 1):
            raise ValueError("absolute weights must total <= 1, and exactly 1 when complete")
        space = _answer_space(self.candidates[0].query)
        if any(_answer_space(c.query) != space for c in self.candidates):
            raise ValueError("all queries must share the same typed answer space")
        object.__setattr__(self, "candidates", tuple(sorted(self.candidates, key=lambda c: c.candidate_id)))


class CandidateStatus(Enum):
    OK = "OK"
    INCONSISTENT = "INCONSISTENT"
    LIMIT = "LIMIT"
    INVALID_QUERY = "INVALID_QUERY"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"


class Route(Enum):
    ANSWER = "ANSWER"
    CLARIFY = "CLARIFY"
    UNKNOWN = "UNKNOWN"
    CONTRADICTION = "CONTRADICTION"
    INCOMPLETE = "INCOMPLETE"
    INCONSISTENT = "INCONSISTENT"


@dataclass(frozen=True, slots=True)
class CandidateResult:
    """Outcome plus input factor ledger; only inference.trace proves execution.

    On preflight/solver failure, factor_uses lists the supplied factors, not
    a claim that they were successfully executed or proved an answer.
    """

    candidate_id: str
    weight: Fraction
    status: CandidateStatus
    inference: InferenceResult | None
    support: tuple[AssignmentValue, ...]
    factor_uses: tuple[FactorUse, ...]
    required_assignments: int
    reason: str | None


@dataclass(frozen=True, slots=True)
class MixtureResult:
    question_id: str
    sort: SortId | None
    domain: tuple[AssignmentValue, ...]
    masses: tuple[float, ...]
    omitted_mass: Fraction
    unresolved_mass: Fraction
    search_complete: bool
    candidates: tuple[CandidateResult, ...]
    route: Route
    answer: AssignmentValue | None


def evaluate_batch(
    batch: AnswerBatch, *, max_assignments: int, max_total_assignments: int,
) -> MixtureResult:
    """Return unconditional accounted masses, never a renormalized survivor set."""
    if not isinstance(batch, AnswerBatch):
        raise TypeError("batch must be AnswerBatch")
    _positive_int(max_assignments)
    _positive_int(max_total_assignments)
    sort, domain = _answer_space(batch.candidates[0].query)
    requirements = tuple(math.prod(len(v.domain) for v in c.graph.variables) for c in batch.candidates)
    total_required = sum(requirements)
    over_total = total_required > max_total_assignments
    omitted = 1 - sum((c.weight for c in batch.candidates), Fraction(0))
    unresolved = omitted
    contributions: dict[AssignmentValue, list[float]] = {v: [] for v in domain}
    outcomes: list[CandidateResult] = []
    all_support: set[AssignmentValue] = set()

    for c, required in zip(batch.candidates, requirements):
        uses = tuple(FactorUse(f.id, f.scope, f.origin) for f in c.graph.factors)
        result = None
        support: tuple[AssignmentValue, ...] = ()
        reason = None
        status = CandidateStatus.OK
        if over_total:
            status = CandidateStatus.LIMIT
            reason = f"batch requires {total_required} assignments; limit is {max_total_assignments}"
        else:
            try:
                result = infer_exact(c.graph, c.query, max_assignments=max_assignments)
                by_value = {item.value: item for item in result.trace.contributions}
                support = tuple(v for v in domain if by_value[v].feasible_assignment_count > 0)
                weighted = {}
                for value in domain:
                    item = by_value[value]
                    probability = item.normalized_probability
                    mass = float(c.weight) * probability
                    if (item.feasible_assignment_count > 0 and probability == 0.0) or (probability > 0.0 and mass == 0.0):
                        raise NumericalInferenceError("positive support lost to probability underflow")
                    weighted[value] = mass
                # Add only after every cell succeeds: a failed candidate is atomic.
                for value, mass in weighted.items():
                    contributions[value].append(mass)
                all_support.update(support)
            except NoConsistentAssignment as error:
                status, reason = CandidateStatus.INCONSISTENT, str(error)
            except StateSpaceTooLarge as error:
                status, reason = CandidateStatus.LIMIT, str(error)
            except UnknownQuery as error:
                status, reason = CandidateStatus.INVALID_QUERY, str(error)
            except NumericalInferenceError as error:
                status, reason = CandidateStatus.NUMERICAL_FAILURE, str(error)
        if status is not CandidateStatus.OK:
            unresolved += c.weight
            result, support = None, ()
        outcomes.append(CandidateResult(c.candidate_id, c.weight, status, result, support, uses, required, reason))

    masses = tuple(math.fsum(contributions[v]) for v in domain)
    if abs(math.fsum(masses) - float(1-unresolved)) > SUM_TOLERANCE:
        raise NumericalInferenceError("mixture mass accounting failed")
    answer = None
    if batch.search_complete and all(x.status is CandidateStatus.INCONSISTENT for x in outcomes):
        route = Route.INCONSISTENT
    elif not batch.search_complete or unresolved > 0:
        route = Route.INCOMPLETE
    elif len(all_support) > 1:
        route = Route.CLARIFY
    elif not all_support:
        raise NumericalInferenceError("successful complete mixture has no support")
    else:
        value = next(iter(all_support))
        if value is EvidenceState.N:
            route = Route.UNKNOWN
        elif value is EvidenceState.B:
            route = Route.CONTRADICTION
        else:
            route, answer = Route.ANSWER, value
    return MixtureResult(batch.question_id, sort, domain, masses, omitted, unresolved,
                         batch.search_complete, tuple(outcomes), route, answer)
