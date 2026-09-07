"""Structural keys, graph identity, and fail-closed validation for M3-B.

Every key here is built from complete typed wrapper values. Identifier strings
participate only as opaque comparison keys; their characters never imply a
role, a direction, or a meaning. Source spans, probabilities, and diagnostics
are deliberately excluded from graph identity.
"""

from __future__ import annotations

import hashlib
import math

from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    Literal,
    PredicateSignature,
    RoleSpec,
    TypedEquality,
    VariableRef,
)

from kotowake.v3.semantics.types import (
    BoundaryRoute,
    CandidateSetError,
    ClarificationReason,
    DiagnosticCode,
    FillerIntent,
    MeaningCandidate,
    MeaningCandidateSet,
    MeaningElementKind,
    MeaningGraph,
    MeaningValidationError,
    SourceSpan,
    SourceSpanError,
    TruthIntent,
)

MINIMUM_REQUESTED_K = 1
MAXIMUM_REQUESTED_K = 8
PROBABILITY_TOLERANCE = 1e-12

_AMBIGUITY_DIAGNOSTICS = (
    DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE,
    DiagnosticCode.AMBIGUOUS_REFERENCE,
    DiagnosticCode.UNRESOLVED_REFERENCE,
)
_REFERENCE_DIAGNOSTICS = (
    DiagnosticCode.UNRESOLVED_REFERENCE,
    DiagnosticCode.AMBIGUOUS_REFERENCE,
)


def id_key(value: object) -> tuple[str, str]:
    """The wrapper class name and the exact opaque value it carries."""
    return (type(value).__name__, value.value)


def constant_key(value: ConstantRef) -> tuple[str, str, str]:
    return ("constant", value.sort.value, value.id.value)


def variable_key(value: VariableRef) -> tuple[str, str, str]:
    return ("variable", value.sort.value, value.id.value)


def term_key(value: object) -> tuple[str, str, str]:
    if isinstance(value, ConstantRef):
        return constant_key(value)
    if isinstance(value, VariableRef):
        return variable_key(value)
    raise TypeError("term must be ConstantRef or VariableRef")


def role_spec_key(value: RoleSpec) -> tuple[str, str, bool]:
    return (value.id.value, value.sort.value, value.required)


def signature_key(value: PredicateSignature) -> tuple[str, tuple[tuple[str, str, bool], ...]]:
    return (value.id.value, tuple(role_spec_key(role) for role in value.roles))


def binding_key(value: Binding) -> tuple[str, tuple[str, str, str]]:
    return (value.role.value, term_key(value.term))


def atom_key(value: Atom) -> tuple[object, ...]:
    return (signature_key(value.signature), tuple(binding_key(binding) for binding in value.bindings))


def literal_key(value: Literal) -> tuple[object, ...]:
    return (value.polarity.value, atom_key(value.atom))


def equality_key(value: TypedEquality) -> tuple[tuple[str, str, str], ...]:
    return tuple(sorted((term_key(value.left), term_key(value.right))))


def canonical_equality(value: TypedEquality) -> TypedEquality:
    """Equality is symmetric, so its two terms are stored in term-key order."""
    if term_key(value.left) <= term_key(value.right):
        return value
    return TypedEquality(value.right, value.left)


def query_key(value: object) -> tuple[object, ...]:
    if isinstance(value, TruthIntent):
        return ("truth", literal_key(value.literal))
    if isinstance(value, FillerIntent):
        return ("filler", literal_key(value.literal), variable_key(value.target))
    raise TypeError("query must be TruthIntent or FillerIntent")


def meaning_graph_key(graph: MeaningGraph) -> tuple[object, ...]:
    """The complete structural identity of one meaning graph."""
    if not isinstance(graph, MeaningGraph):
        raise TypeError("graph must be MeaningGraph")
    return (
        tuple(sorted(literal_key(item) for item in graph.literals)),
        tuple(sorted(equality_key(item) for item in graph.equalities)),
        tuple(variable_key(item) for item in graph.local_variables),
        None if graph.query is None else query_key(graph.query),
    )


def meaning_graph_sha256(graph: MeaningGraph) -> str:
    """Storage and split identity only; never a semantic similarity measure."""
    from kotowake.v3.semantics.serialization import graph_canonical_bytes

    return hashlib.sha256(graph_canonical_bytes(graph)).hexdigest()


def span_order_key(value: SourceSpan) -> tuple[str, int, int, int, int]:
    return (
        value.element.kind.value,
        value.element.index,
        value.utterance_index,
        value.start,
        value.end,
    )


def graph_terms(graph: MeaningGraph) -> tuple[object, ...]:
    """Every term position of the graph, including the query literal."""
    items: list[object] = []
    for item in graph.literals:
        items.extend(binding.term for binding in item.atom.bindings)
    for item in graph.equalities:
        items.append(item.left)
        items.append(item.right)
    if graph.query is not None:
        items.extend(binding.term for binding in graph.query.literal.atom.bindings)
    return tuple(items)


def graph_signatures(graph: MeaningGraph) -> tuple[PredicateSignature, ...]:
    items = [item.atom.signature for item in graph.literals]
    if graph.query is not None:
        items.append(graph.query.literal.atom.signature)
    return tuple(items)


def graph_element_refs(graph: MeaningGraph) -> tuple[tuple[MeaningElementKind, int], ...]:
    items = [(MeaningElementKind.LITERAL, index) for index in range(len(graph.literals))]
    items += [(MeaningElementKind.EQUALITY, index) for index in range(len(graph.equalities))]
    if graph.query is not None:
        items.append((MeaningElementKind.QUERY, 0))
    return tuple(items)


def expected_unresolved_variables(graph: MeaningGraph) -> tuple[VariableRef, ...]:
    """Graph variables that are neither declared local nor the filler target."""
    variables = {term for term in graph_terms(graph) if isinstance(term, VariableRef)}
    excluded = set(graph.local_variables)
    if isinstance(graph.query, FillerIntent):
        excluded.add(graph.query.target)
    remaining = variables - excluded
    return tuple(sorted(remaining, key=lambda item: (item.sort.value, item.id.value)))


def _validate_registry_closure(graph: MeaningGraph) -> None:
    variable_sorts: dict[object, object] = {}
    symbol_sorts: dict[object, object] = {}
    terms = list(graph_terms(graph)) + list(graph.local_variables)
    if isinstance(graph.query, FillerIntent):
        terms.append(graph.query.target)
    for term in terms:
        if isinstance(term, VariableRef):
            known = variable_sorts.setdefault(term.id, term.sort)
            if known != term.sort:
                raise MeaningValidationError("one variable identifier carries two sorts")
        else:
            known = symbol_sorts.setdefault(term.id, term.sort)
            if known != term.sort:
                raise MeaningValidationError("one constant symbol carries two sorts")
    signatures: dict[object, PredicateSignature] = {}
    for signature in graph_signatures(graph):
        known_signature = signatures.setdefault(signature.id, signature)
        if known_signature != signature:
            raise MeaningValidationError("one predicate identifier carries two signatures")


def _validate_local_variables(graph: MeaningGraph) -> None:
    declared = graph.local_variables
    keys = [(item.sort.value, item.id.value) for item in declared]
    if len(set(keys)) != len(keys):
        raise MeaningValidationError("duplicate declared local variable")
    if keys != sorted(keys):
        raise MeaningValidationError("declared local variables must arrive in canonical order")
    counts: dict[VariableRef, int] = {}
    for term in graph_terms(graph):
        if isinstance(term, VariableRef):
            counts[term] = counts.get(term, 0) + 1
    for item in declared:
        if counts.get(item, 0) < 2:
            raise MeaningValidationError("a declared local variable must occur at least twice")
    if isinstance(graph.query, FillerIntent) and graph.query.target in declared:
        raise MeaningValidationError("a filler target must not be declared local")


def validate_graph_invariants(graph: MeaningGraph) -> None:
    """Registry closure and local-join declarations of one canonical graph."""
    _validate_registry_closure(graph)
    _validate_local_variables(graph)


def _validate_span_sequence(candidate: MeaningCandidate) -> None:
    spans = candidate.source_spans
    if not spans:
        raise SourceSpanError("a candidate requires at least one source span")
    keys = [span_order_key(item) for item in spans]
    if len(set(keys)) != len(keys):
        raise SourceSpanError("duplicate candidate source span")
    if keys != sorted(keys):
        raise SourceSpanError("candidate source spans must arrive in canonical order")


def _validate_span_grounding(candidate: MeaningCandidate) -> None:
    available = set(graph_element_refs(candidate.graph))
    targeted = {(item.element.kind, item.element.index) for item in candidate.source_spans}
    if not targeted <= available:
        raise MeaningValidationError("a source span targets an absent graph element")
    if available - targeted:
        raise MeaningValidationError("every graph element requires at least one source span")


def _validate_diagnostics(candidate: MeaningCandidate) -> None:
    values = [item.value for item in candidate.diagnostics]
    if len(set(values)) != len(values):
        raise MeaningValidationError("duplicate candidate diagnostic")
    if values != sorted(values):
        raise MeaningValidationError("candidate diagnostics must arrive in canonical order")
    if candidate.unresolved_variables and not any(
        item in candidate.diagnostics for item in _REFERENCE_DIAGNOSTICS
    ):
        raise MeaningValidationError("unresolved references require a reference diagnostic")


def validate_candidate_invariants(candidate: MeaningCandidate) -> None:
    """Span sequencing, element grounding, variable accounting, diagnostics."""
    _validate_span_sequence(candidate)
    _validate_span_grounding(candidate)
    expected = expected_unresolved_variables(candidate.graph)
    if candidate.unresolved_variables != expected:
        raise MeaningValidationError("unresolved variables must equal the derived expectation")
    _validate_diagnostics(candidate)


def _validate_utterances(value: MeaningCandidateSet) -> None:
    if not value.utterances:
        raise CandidateSetError("a candidate set requires at least one utterance")
    for item in value.utterances:
        if not item.strip():
            raise CandidateSetError("an utterance requires at least one non-whitespace character")


def _validate_span_bounds(value: MeaningCandidateSet) -> None:
    for candidate in value.candidates:
        for span in candidate.source_spans:
            if span.utterance_index >= len(value.utterances):
                raise CandidateSetError("a source span addresses an absent utterance")
            utterance = value.utterances[span.utterance_index]
            if span.end > len(utterance):
                raise CandidateSetError("a source span exceeds its utterance")
            if not utterance[span.start : span.end].strip():
                raise CandidateSetError("a source span selects only whitespace")


def _validate_storage_order(value: MeaningCandidateSet) -> None:
    from kotowake.v3.semantics.serialization import graph_canonical_bytes

    graph_keys = [meaning_graph_key(candidate.graph) for candidate in value.candidates]
    if len(set(graph_keys)) != len(graph_keys):
        raise CandidateSetError("duplicate candidate graph")
    order = [
        (-candidate.log_probability, graph_canonical_bytes(candidate.graph))
        for candidate in value.candidates
    ]
    if order != sorted(order):
        raise CandidateSetError("candidates must arrive in canonical storage order")


def _validate_probabilities(value: MeaningCandidateSet) -> None:
    if len(value.candidates) == 1 and value.candidates[0].log_probability != 0.0:
        raise CandidateSetError("a one-candidate set uses exactly positive zero")
    total = math.fsum(math.exp(candidate.log_probability) for candidate in value.candidates)
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise CandidateSetError("candidate probabilities must already be normalized")


def _validate_truncation(value: MeaningCandidateSet) -> None:
    truncated = [
        DiagnosticCode.TRUNCATED_NBEST in candidate.diagnostics for candidate in value.candidates
    ]
    if any(truncated) and not all(truncated):
        raise CandidateSetError("truncation must be recorded on every candidate or on none")


def validate_candidate_set_invariants(value: MeaningCandidateSet) -> None:
    """Utterance, k, grounding, uniqueness, ordering, probability, truncation."""
    _validate_utterances(value)
    if not MINIMUM_REQUESTED_K <= value.requested_k <= MAXIMUM_REQUESTED_K:
        raise CandidateSetError("requested k must be from one through eight")
    if not value.candidates:
        raise CandidateSetError("a candidate set requires at least one candidate")
    if len(value.candidates) > value.requested_k:
        raise CandidateSetError("a candidate set may not exceed requested k")
    _validate_span_bounds(value)
    _validate_storage_order(value)
    _validate_probabilities(value)
    _validate_truncation(value)


def top_candidates(value: MeaningCandidateSet) -> tuple[MeaningCandidate, ...]:
    """Every exact maximizer of log probability; no tolerance is applied."""
    highest = max(candidate.log_probability for candidate in value.candidates)
    return tuple(
        candidate for candidate in value.candidates if candidate.log_probability == highest
    )


def derive_best_candidate(value: MeaningCandidateSet) -> MeaningCandidate | None:
    top = top_candidates(value)
    return top[0] if len(top) == 1 else None


def derive_route(value: MeaningCandidateSet) -> BoundaryRoute:
    if all(
        DiagnosticCode.TRUNCATED_NBEST in candidate.diagnostics for candidate in value.candidates
    ):
        return BoundaryRoute.INCOMPLETE_SEARCH
    top = top_candidates(value)
    if len(top) > 1:
        return BoundaryRoute.CLARIFICATION
    if any(candidate.unresolved_variables for candidate in top):
        return BoundaryRoute.CLARIFICATION
    if any(item in candidate.diagnostics for candidate in top for item in _AMBIGUITY_DIAGNOSTICS):
        return BoundaryRoute.CLARIFICATION
    return BoundaryRoute.READY


def derive_clarification_reasons(value: MeaningCandidateSet) -> tuple[ClarificationReason, ...]:
    route = derive_route(value)
    if route is BoundaryRoute.INCOMPLETE_SEARCH:
        return (ClarificationReason.TRUNCATED_NBEST,)
    if route is BoundaryRoute.READY:
        return ()
    top = top_candidates(value)
    reasons: set[ClarificationReason] = set()
    if len(top) > 1:
        reasons.add(ClarificationReason.EXACT_TOP_TIE)
    if any(candidate.unresolved_variables for candidate in top):
        reasons.add(ClarificationReason.UNRESOLVED_REFERENCE)
    for candidate in top:
        for item in _AMBIGUITY_DIAGNOSTICS:
            if item in candidate.diagnostics:
                reasons.add(ClarificationReason(item.value))
    return tuple(sorted(reasons, key=lambda item: item.value))
