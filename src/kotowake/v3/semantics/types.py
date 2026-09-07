"""Immutable typed meaning-candidate values for the V3-M3-B boundary.

This module holds the complete public value model of an already proposed
N-best interpretation set. Identifiers are opaque: nothing here reads their
characters, tokenizes text, generates candidates, decides truth, or ranks.

Validation is fail-closed. Wrong Python container, scalar, or wrapper types
raise ``TypeError``; invalid values raise the specific ``M3Error`` subclass
fixed by the data contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TypeAlias

from kotowake.v3.core.types import Literal, TypedEquality, VariableRef


class M3Error(ValueError):
    """Base exception for the typed meaning-candidate boundary."""


class SourceSpanError(M3Error):
    """Raised for invalid static span coordinates or span target syntax."""


class MeaningValidationError(M3Error):
    """Raised for graph, registry, query, variable, diagnostic, or grounding faults."""


class CandidateSetError(M3Error):
    """Raised for utterance, k, ordering, probability, tie, or truncation faults."""


class MeaningSerializationError(M3Error):
    """Raised for byte, JSON, schema, key, wrapper-tag, or float-format faults."""


class MeaningElementKind(Enum):
    """The kind of graph element a source span targets."""

    EQUALITY = "equality"
    LITERAL = "literal"
    QUERY = "query"


class DiagnosticCode(Enum):
    """A parser diagnostic; never truth, posterior, or permission to answer."""

    AMBIGUOUS_PARTICLE_ROLE = "ambiguous_particle_role"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    TRUNCATED_NBEST = "truncated_nbest"
    UNRESOLVED_REFERENCE = "unresolved_reference"


class BoundaryRoute(Enum):
    """The structural route derived without any learned threshold."""

    CLARIFICATION = "clarification"
    INCOMPLETE_SEARCH = "incomplete_search"
    READY = "ready"


class ClarificationReason(Enum):
    """Why the structural route is not ready; question policy belongs to M4."""

    AMBIGUOUS_PARTICLE_ROLE = "ambiguous_particle_role"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    EXACT_TOP_TIE = "exact_top_tie"
    TRUNCATED_NBEST = "truncated_nbest"
    UNRESOLVED_REFERENCE = "unresolved_reference"


def _require_instance(value: object, expected: type | tuple[type, ...], label: str) -> None:
    if not isinstance(value, expected):
        names = expected.__name__ if isinstance(expected, type) else " or ".join(item.__name__ for item in expected)
        raise TypeError(f"{label} must be {names}")


def _require_tuple(value: object, label: str) -> tuple[object, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{label} must be a tuple")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be a built-in non-boolean int")
    return value


@dataclass(frozen=True, slots=True)
class MeaningElementRef:
    """A reference to one canonical element of a meaning graph."""

    kind: MeaningElementKind
    index: int

    def __post_init__(self) -> None:
        _require_instance(self.kind, MeaningElementKind, "element kind")
        index = _require_exact_int(self.index, "element index")
        if index < 0:
            raise SourceSpanError("element index must be at least zero")


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """A half-open code-point interval of one utterance targeting one element."""

    element: MeaningElementRef
    utterance_index: int
    start: int
    end: int

    def __post_init__(self) -> None:
        _require_instance(self.element, MeaningElementRef, "span element")
        utterance_index = _require_exact_int(self.utterance_index, "span utterance index")
        start = _require_exact_int(self.start, "span start")
        end = _require_exact_int(self.end, "span end")
        if utterance_index < 0:
            raise SourceSpanError("span utterance index must be at least zero")
        if start < 0:
            raise SourceSpanError("span start must be at least zero")
        if end <= start:
            raise SourceSpanError("span end must be greater than span start")


@dataclass(frozen=True, slots=True)
class TruthIntent:
    """A question about the polarity-bearing literal it carries."""

    literal: Literal

    def __post_init__(self) -> None:
        _require_instance(self.literal, Literal, "query literal")


@dataclass(frozen=True, slots=True)
class FillerIntent:
    """A question about the one variable binding requested from its literal."""

    literal: Literal
    target: VariableRef

    def __post_init__(self) -> None:
        _require_instance(self.literal, Literal, "query literal")
        _require_instance(self.target, VariableRef, "query target")
        occurrences = sum(1 for binding in self.literal.atom.bindings if binding.term == self.target)
        if occurrences != 1:
            raise MeaningValidationError("filler target must fill exactly one binding of its literal")


MeaningQuery: TypeAlias = TruthIntent | FillerIntent


@dataclass(frozen=True, slots=True)
class MeaningGraph:
    """One typed interpretation: factual literals, equalities, and one query."""

    literals: tuple[Literal, ...]
    equalities: tuple[TypedEquality, ...]
    local_variables: tuple[VariableRef, ...]
    query: MeaningQuery | None

    def __post_init__(self) -> None:
        from kotowake.v3.semantics.validation import (
            canonical_equality,
            equality_key,
            literal_key,
            validate_graph_invariants,
        )

        literals = _require_tuple(self.literals, "graph literals")
        for item in literals:
            _require_instance(item, Literal, "graph literal")
        equalities = _require_tuple(self.equalities, "graph equalities")
        for item in equalities:
            _require_instance(item, TypedEquality, "graph equality")
        local_variables = _require_tuple(self.local_variables, "graph local variables")
        for item in local_variables:
            _require_instance(item, VariableRef, "graph local variable")
        if self.query is not None:
            _require_instance(self.query, (TruthIntent, FillerIntent), "graph query")

        if not literals and not equalities and self.query is None:
            raise MeaningValidationError("a meaning graph requires at least one literal, equality, or query")

        literal_keys = [literal_key(item) for item in literals]
        if len(set(literal_keys)) != len(literal_keys):
            raise MeaningValidationError("duplicate meaning graph literal")
        canonical_equalities = tuple(canonical_equality(item) for item in equalities)
        equality_keys = [equality_key(item) for item in canonical_equalities]
        if len(set(equality_keys)) != len(equality_keys):
            raise MeaningValidationError("duplicate meaning graph equality")

        object.__setattr__(self, "literals", tuple(sorted(literals, key=literal_key)))
        object.__setattr__(self, "equalities", tuple(sorted(canonical_equalities, key=equality_key)))
        validate_graph_invariants(self)


@dataclass(frozen=True, slots=True)
class MeaningCandidate:
    """One validated interpretation with its grounding, gaps, and diagnostics."""

    graph: MeaningGraph
    log_probability: float
    source_spans: tuple[SourceSpan, ...]
    unresolved_variables: tuple[VariableRef, ...]
    diagnostics: tuple[DiagnosticCode, ...]

    def __post_init__(self) -> None:
        from kotowake.v3.semantics.validation import validate_candidate_invariants

        _require_instance(self.graph, MeaningGraph, "candidate graph")
        if type(self.log_probability) is not float:
            raise TypeError("candidate log probability must be a built-in float")
        spans = _require_tuple(self.source_spans, "candidate source spans")
        for item in spans:
            _require_instance(item, SourceSpan, "candidate source span")
        unresolved = _require_tuple(self.unresolved_variables, "candidate unresolved variables")
        for item in unresolved:
            _require_instance(item, VariableRef, "candidate unresolved variable")
        diagnostics = _require_tuple(self.diagnostics, "candidate diagnostics")
        for item in diagnostics:
            _require_instance(item, DiagnosticCode, "candidate diagnostic")

        value = self.log_probability
        if not math.isfinite(value):
            raise CandidateSetError("candidate log probability must be finite")
        if value > 0.0:
            raise CandidateSetError("candidate log probability must be at most zero")
        if value == 0.0 and math.copysign(1.0, value) < 0.0:
            raise CandidateSetError("candidate log probability must not be negative zero")

        validate_candidate_invariants(self)


@dataclass(frozen=True, slots=True)
class MeaningCandidateSet:
    """The complete N-best boundary value for one utterance tuple."""

    utterances: tuple[str, ...]
    requested_k: int
    candidates: tuple[MeaningCandidate, ...]

    def __post_init__(self) -> None:
        from kotowake.v3.semantics.validation import validate_candidate_set_invariants

        utterances = _require_tuple(self.utterances, "utterances")
        for item in utterances:
            if type(item) is not str:
                raise TypeError("utterance must be a built-in str")
        _require_exact_int(self.requested_k, "requested k")
        candidates = _require_tuple(self.candidates, "candidates")
        for item in candidates:
            _require_instance(item, MeaningCandidate, "candidate")

        validate_candidate_set_invariants(self)

    @property
    def best_candidate(self) -> MeaningCandidate | None:
        """The sole exact maximizer, or ``None`` when the top is exactly tied."""
        from kotowake.v3.semantics.validation import derive_best_candidate

        return derive_best_candidate(self)

    @property
    def route(self) -> BoundaryRoute:
        """The structural route; it uses no learned or soft threshold."""
        from kotowake.v3.semantics.validation import derive_route

        return derive_route(self)

    @property
    def clarification_reasons(self) -> tuple[ClarificationReason, ...]:
        """Why the route is not ready; M4 owns question selection and wording."""
        from kotowake.v3.semantics.validation import derive_clarification_reasons

        return derive_clarification_reasons(self)
