"""Stable complete-enumeration inference for validated finite factor graphs."""

from __future__ import annotations

import itertools
import math

from .factors import FactorGraph
from .results import (
    FactorUse,
    InferenceResult,
    InferenceTrace,
    MarginalContribution,
    Posterior,
    Query,
    TruthQuery,
    ValueQuery,
)
from .types import FactorId, VarId
from .variables import AssignmentValue, EvidenceVar, GraphVar, ValueVar


class InferenceError(Exception):
    """Base class for solver-time failures."""


class UnknownQuery(InferenceError):
    """Raised when a well-formed query has no exact graph target."""

    def __init__(self, query: Query) -> None:
        self.query = query
        super().__init__("query is not represented by this graph")


class StateSpaceTooLarge(InferenceError):
    """Raised before enumeration when a graph exceeds the explicit limit."""

    def __init__(self, required_assignments: int, max_assignments: int) -> None:
        self.required_assignments = required_assignments
        self.max_assignments = max_assignments
        super().__init__(
            f"state space requires {required_assignments} assignments; limit is {max_assignments}"
        )


class NoConsistentAssignment(InferenceError):
    """Raised only when every complete assignment has zero joint potential."""

    def __init__(self, assignment_count: int, considered_factor_ids: tuple[FactorId, ...]) -> None:
        self.assignment_count = assignment_count
        self.considered_factor_ids = considered_factor_ids
        super().__init__("no complete assignment has finite joint weight")


class NumericalInferenceError(InferenceError):
    """Raised when finite inputs cannot produce a finite log-space result."""


def _logsumexp(values: list[float]) -> float:
    finite = tuple(value for value in values if math.isfinite(value))
    if not finite:
        return -math.inf
    maximum = max(finite)
    try:
        scaled_sum = math.fsum(math.exp(value - maximum) for value in finite)
    except (OverflowError, ValueError) as error:
        raise NumericalInferenceError("log-sum-exp failed") from error
    if not math.isfinite(scaled_sum) or scaled_sum <= 0.0:
        raise NumericalInferenceError("log-sum-exp produced an invalid scaled sum")
    result = maximum + math.log(scaled_sum)
    if not math.isfinite(result):
        raise NumericalInferenceError("log-sum-exp produced a non-finite result")
    return result


def _resolve_query(graph: FactorGraph, query: Query) -> GraphVar:
    if isinstance(query, TruthQuery):
        matches = tuple(
            variable
            for variable in graph.variables
            if isinstance(variable, EvidenceVar) and variable.atom == query.atom
        )
        if not matches:
            raise UnknownQuery(query)
        return matches[0]
    if isinstance(query, ValueQuery):
        matches = tuple(
            variable
            for variable in graph.variables
            if isinstance(variable, ValueVar) and variable.id == query.variable.id
        )
        if len(matches) != 1 or matches[0] != query.variable:
            raise UnknownQuery(query)
        return matches[0]
    raise TypeError("query must be TruthQuery or ValueQuery")


def _factor_cell_index(
    scope: tuple[VarId, ...],
    positions_by_variable: dict[VarId, dict[AssignmentValue, int]],
    assignment: dict[VarId, AssignmentValue],
) -> int:
    index = 0
    for variable_id in scope:
        positions = positions_by_variable[variable_id]
        index = index * len(positions) + positions[assignment[variable_id]]
    return index


def infer_exact(
    graph: FactorGraph,
    query: Query,
    *,
    max_assignments: int,
) -> InferenceResult:
    """Enumerate every finite assignment and return the exact normalized marginal."""

    if not isinstance(graph, FactorGraph):
        raise TypeError("graph must be FactorGraph")
    if not isinstance(query, (TruthQuery, ValueQuery)):
        raise TypeError("query must be TruthQuery or ValueQuery")
    if type(max_assignments) is not int:
        raise TypeError("max_assignments must be int")
    if max_assignments <= 0:
        raise ValueError("max_assignments must be positive")

    query_variable = _resolve_query(graph, query)
    total_assignment_count = math.prod(len(variable.domain) for variable in graph.variables)
    if total_assignment_count > max_assignments:
        raise StateSpaceTooLarge(total_assignment_count, max_assignments)

    domains_by_variable: dict[VarId, tuple[AssignmentValue, ...]] = {
        variable.id: variable.domain for variable in graph.variables
    }
    positions_by_variable: dict[VarId, dict[AssignmentValue, int]] = {
        variable_id: {value: index for index, value in enumerate(domain)}
        for variable_id, domain in domains_by_variable.items()
    }
    query_domain = domains_by_variable[query_variable.id]
    log_weights_by_value: dict[AssignmentValue, list[float]] = {
        value: [] for value in query_domain
    }
    feasible_counts: dict[AssignmentValue, int] = {value: 0 for value in query_domain}

    domains_in_order = tuple(domains_by_variable[variable.id] for variable in graph.variables)
    for values in itertools.product(*domains_in_order):
        assignment = {
            variable.id: value
            for variable, value in zip(graph.variables, values)
        }
        selected_log_potentials: list[float] = []
        impossible = False
        for factor in graph.factors:
            cell = factor.log_potential[
                _factor_cell_index(factor.scope, positions_by_variable, assignment)
            ]
            if cell == -math.inf:
                impossible = True
                break
            selected_log_potentials.append(cell)
        if impossible:
            continue
        try:
            log_weight = math.fsum(selected_log_potentials)
        except (OverflowError, ValueError) as error:
            raise NumericalInferenceError("joint log-potential sum failed") from error
        if not math.isfinite(log_weight):
            raise NumericalInferenceError("joint log-potential sum is non-finite")
        query_value = assignment[query_variable.id]
        log_weights_by_value[query_value].append(log_weight)
        feasible_counts[query_value] += 1

    feasible_assignment_count = sum(feasible_counts.values())
    factor_ids = tuple(factor.id for factor in graph.factors)
    if feasible_assignment_count == 0:
        raise NoConsistentAssignment(total_assignment_count, factor_ids)

    log_masses = tuple(_logsumexp(log_weights_by_value[value]) for value in query_domain)
    log_partition = _logsumexp(list(log_masses))
    raw_probabilities = tuple(
        0.0 if log_mass == -math.inf else math.exp(log_mass - log_partition)
        for log_mass in log_masses
    )
    probability_sum = math.fsum(raw_probabilities)
    if not math.isfinite(probability_sum) or probability_sum <= 0.0:
        raise NumericalInferenceError("posterior normalization produced an invalid sum")
    probabilities = tuple(float(value / probability_sum) for value in raw_probabilities)
    posterior = Posterior(query_variable.id, query_domain, probabilities)
    contributions = tuple(
        MarginalContribution(
            value,
            log_mass,
            probability,
            feasible_counts[value],
        )
        for value, log_mass, probability in zip(query_domain, log_masses, probabilities)
    )
    factor_uses = tuple(
        FactorUse(factor.id, factor.scope, factor.origin)
        for factor in graph.factors
    )
    if tuple(factor_use.factor_id for factor_use in factor_uses) != factor_ids:
        raise NumericalInferenceError("trace factor construction did not preserve graph factors")
    trace = InferenceTrace(
        query=query,
        resolved_variable_id=query_variable.id,
        posterior=posterior,
        factor_uses=factor_uses,
        contributions=contributions,
        total_assignment_count=total_assignment_count,
        feasible_assignment_count=feasible_assignment_count,
        log_partition=log_partition,
    )
    return InferenceResult(posterior, trace)


__all__ = [
    "InferenceError",
    "NoConsistentAssignment",
    "NumericalInferenceError",
    "StateSpaceTooLarge",
    "UnknownQuery",
    "infer_exact",
]
