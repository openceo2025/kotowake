"""Immutable query, posterior, and aggregate-trace result objects."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypeAlias

from .evidence import EvidenceState
from .factors import FactorMode, FactorOrigin
from .types import Atom, FactorId, VarId
from .variables import AssignmentValue, ValueVar


def _require_count(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be int")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def _require_log_mass(value: object, label: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{label} must be float")
    if math.isnan(value) or value == math.inf:
        raise ValueError(f"{label} must be finite or -math.inf")
    return value


def _require_probability(value: object, label: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{label} must be float")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return value


def _require_assignment_value(value: object, label: str) -> AssignmentValue:
    if not isinstance(value, (EvidenceState,)):
        from .types import SymbolId

        if not isinstance(value, SymbolId):
            raise TypeError(f"{label} must be SymbolId or EvidenceState")
    return value


@dataclass(frozen=True, slots=True)
class TruthQuery:
    """A request for the evidence-state marginal of one atom."""

    atom: Atom

    def __post_init__(self) -> None:
        if not isinstance(self.atom, Atom):
            raise TypeError("truth query atom must be Atom")


@dataclass(frozen=True, slots=True)
class ValueQuery:
    """A request for the value marginal of one complete value variable."""

    variable: ValueVar

    def __post_init__(self) -> None:
        if not isinstance(self.variable, ValueVar):
            raise TypeError("value query variable must be ValueVar")


Query: TypeAlias = TruthQuery | ValueQuery


@dataclass(frozen=True, slots=True)
class Posterior:
    """A validated probability distribution over exactly one graph variable."""

    variable_id: VarId
    domain: tuple[AssignmentValue, ...]
    probabilities: tuple[float, ...]

    SUM_TOLERANCE = 1e-12

    def __post_init__(self) -> None:
        if not isinstance(self.variable_id, VarId):
            raise TypeError("posterior variable_id must be VarId")
        if not isinstance(self.domain, tuple):
            raise TypeError("posterior domain must be a tuple")
        if not isinstance(self.probabilities, tuple):
            raise TypeError("posterior probabilities must be a tuple")
        if not self.domain:
            raise ValueError("posterior domain must be non-empty")
        if len(self.domain) != len(self.probabilities):
            raise ValueError("posterior domain and probabilities must have equal length")
        for value in self.domain:
            _require_assignment_value(value, "posterior domain value")
        if len(set(self.domain)) != len(self.domain):
            raise ValueError("posterior domain must not contain duplicates")
        first_type = type(self.domain[0])
        if any(type(value) is not first_type for value in self.domain):
            raise TypeError("posterior domain must not mix value kinds")
        values = tuple(_require_probability(value, "posterior probability") for value in self.probabilities)
        if abs(math.fsum(values) - 1.0) > self.SUM_TOLERANCE:
            raise ValueError("posterior probabilities must sum to one within tolerance")

    @property
    def maximizers(self) -> tuple[AssignmentValue, ...]:
        maximum = max(self.probabilities)
        return tuple(value for value, probability in zip(self.domain, self.probabilities) if probability == maximum)

    @property
    def map_value(self) -> AssignmentValue | None:
        maximizers = self.maximizers
        return maximizers[0] if len(maximizers) == 1 else None

    @property
    def entropy(self) -> float:
        return -math.fsum(
            probability * math.log(probability)
            for probability in self.probabilities
            if probability != 0.0
        )

    @property
    def margin(self) -> float:
        if len(self.probabilities) == 1:
            return 1.0
        ordered = sorted(self.probabilities, reverse=True)
        return ordered[0] - ordered[1]


@dataclass(frozen=True, slots=True)
class FactorUse:
    """The provenance and scope of one factor consumed by exact inference."""

    factor_id: FactorId
    scope: tuple[VarId, ...]
    origin: FactorOrigin

    def __post_init__(self) -> None:
        if not isinstance(self.factor_id, FactorId):
            raise TypeError("factor use factor_id must be FactorId")
        if not isinstance(self.scope, tuple):
            raise TypeError("factor use scope must be a tuple")
        for variable_id in self.scope:
            if not isinstance(variable_id, VarId):
                raise TypeError("factor use scope values must be VarId")
        if not isinstance(self.origin, FactorOrigin):
            raise TypeError("factor use origin must be FactorOrigin")


@dataclass(frozen=True, slots=True)
class MarginalContribution:
    """Aggregate marginal mass and feasible-state count for one query value."""

    value: AssignmentValue
    log_unnormalized_mass: float
    normalized_probability: float
    feasible_assignment_count: int

    def __post_init__(self) -> None:
        _require_assignment_value(self.value, "marginal contribution value")
        _require_log_mass(self.log_unnormalized_mass, "marginal contribution log mass")
        _require_probability(self.normalized_probability, "marginal contribution probability")
        _require_count(self.feasible_assignment_count, "marginal contribution feasible count")


@dataclass(frozen=True, slots=True)
class InferenceTrace:
    """A bounded, factor-grounded record of one successful exact inference."""

    query: Query
    resolved_variable_id: VarId
    posterior: Posterior
    factor_uses: tuple[FactorUse, ...]
    contributions: tuple[MarginalContribution, ...]
    total_assignment_count: int
    feasible_assignment_count: int
    log_partition: float
    algorithm: str = "exact_enumeration.v1"

    def __post_init__(self) -> None:
        if not isinstance(self.query, (TruthQuery, ValueQuery)):
            raise TypeError("trace query must be TruthQuery or ValueQuery")
        if not isinstance(self.resolved_variable_id, VarId):
            raise TypeError("trace resolved_variable_id must be VarId")
        if not isinstance(self.posterior, Posterior):
            raise TypeError("trace posterior must be Posterior")
        if self.resolved_variable_id != self.posterior.variable_id:
            raise ValueError("trace resolved variable must equal posterior variable")
        if not isinstance(self.factor_uses, tuple):
            raise TypeError("trace factor_uses must be a tuple")
        if not isinstance(self.contributions, tuple):
            raise TypeError("trace contributions must be a tuple")
        for factor_use in self.factor_uses:
            if not isinstance(factor_use, FactorUse):
                raise TypeError("trace factor uses must be FactorUse")
        factor_ids = tuple(factor_use.factor_id for factor_use in self.factor_uses)
        if factor_ids != tuple(sorted(factor_ids, key=lambda factor_id: factor_id.value)):
            raise ValueError("trace factor uses must be sorted by factor id")
        if len(set(factor_ids)) != len(factor_ids):
            raise ValueError("trace factor uses must not contain duplicate factor ids")
        for contribution in self.contributions:
            if not isinstance(contribution, MarginalContribution):
                raise TypeError("trace contributions must be MarginalContribution")
        if tuple(contribution.value for contribution in self.contributions) != self.posterior.domain:
            raise ValueError("trace contribution values must equal posterior domain")
        if tuple(contribution.normalized_probability for contribution in self.contributions) != self.posterior.probabilities:
            raise ValueError("trace contribution probabilities must equal posterior probabilities")
        total = _require_count(self.total_assignment_count, "trace total assignment count")
        feasible = _require_count(self.feasible_assignment_count, "trace feasible assignment count")
        if feasible > total:
            raise ValueError("trace feasible assignment count cannot exceed total")
        if sum(item.feasible_assignment_count for item in self.contributions) != feasible:
            raise ValueError("trace contribution counts must sum to feasible count")
        _require_log_mass(self.log_partition, "trace log partition")
        if not math.isfinite(self.log_partition):
            raise ValueError("successful trace log partition must be finite")
        if self.algorithm != "exact_enumeration.v1":
            raise ValueError("trace algorithm must be exact_enumeration.v1")
        if isinstance(self.query, ValueQuery):
            if self.posterior.domain != self.query.variable.domain:
                raise ValueError("value query posterior domain must equal query domain")
        else:
            if self.posterior.domain != (
                EvidenceState.N,
                EvidenceState.T,
                EvidenceState.F,
                EvidenceState.B,
            ):
                raise ValueError("truth query posterior domain must be N/T/F/B")

    @property
    def reasoning_modes(self) -> tuple[FactorMode, ...]:
        return tuple(sorted({factor_use.origin.mode for factor_use in self.factor_uses}, key=lambda mode: mode.value))


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """The returned posterior and the trace that produced it."""

    posterior: Posterior
    trace: InferenceTrace

    def __post_init__(self) -> None:
        if not isinstance(self.posterior, Posterior):
            raise TypeError("inference result posterior must be Posterior")
        if not isinstance(self.trace, InferenceTrace):
            raise TypeError("inference result trace must be InferenceTrace")
        if self.posterior != self.trace.posterior:
            raise ValueError("inference result posterior must equal trace posterior")


__all__ = [
    "FactorUse",
    "InferenceResult",
    "InferenceTrace",
    "MarginalContribution",
    "Posterior",
    "Query",
    "TruthQuery",
    "ValueQuery",
]
