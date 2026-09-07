"""Structural identity and fail-closed validation tests for M3-B.

All identifiers are synthetic and opaque. Directed role pairs here are named
only to make the fixtures readable; the implementation must never read them.
"""

from __future__ import annotations

import math

import pytest

from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    Literal,
    Polarity,
    PredicateId,
    PredicateSignature,
    RoleId,
    RoleSpec,
    SortId,
    SymbolId,
    TypedEquality,
    VarId,
    VariableRef,
)

from kotowake.v3.semantics import (
    BoundaryRoute,
    CandidateSetError,
    ClarificationReason,
    DiagnosticCode,
    FillerIntent,
    MeaningCandidate,
    MeaningCandidateSet,
    MeaningElementKind,
    MeaningElementRef,
    MeaningGraph,
    MeaningValidationError,
    SourceSpan,
    SourceSpanError,
    TruthIntent,
    meaning_graph_key,
    meaning_graph_sha256,
)
from kotowake.v3.semantics.serialization import graph_canonical_bytes

SORT = SortId("s0")
OTHER_SORT = SortId("s1")


def const(name: str, sort: SortId = SORT) -> ConstantRef:
    return ConstantRef(SymbolId(name), sort)


def var(name: str, sort: SortId = SORT) -> VariableRef:
    return VariableRef(VarId(name), sort)


def atom(predicate: str, **bindings: object) -> Atom:
    signature = PredicateSignature(
        PredicateId(predicate),
        tuple(RoleSpec(RoleId(role), SORT, True) for role in sorted(bindings)),
    )
    return Atom(signature, tuple(Binding(RoleId(role), term) for role, term in bindings.items()))


def literal(predicate: str, polarity: Polarity = Polarity.POSITIVE, **bindings: object) -> Literal:
    return Literal(atom(predicate, **bindings), polarity)


def span(
    kind: MeaningElementKind,
    index: int,
    utterance_index: int = 0,
    start: int = 0,
    end: int = 1,
) -> SourceSpan:
    return SourceSpan(MeaningElementRef(kind, index), utterance_index, start, end)


def span_order_key(item: SourceSpan) -> tuple[str, int, int, int, int]:
    return (
        item.element.kind.value,
        item.element.index,
        item.utterance_index,
        item.start,
        item.end,
    )


def graph_spans(graph: MeaningGraph) -> tuple[SourceSpan, ...]:
    items = [span(MeaningElementKind.LITERAL, index) for index in range(len(graph.literals))]
    items += [span(MeaningElementKind.EQUALITY, index) for index in range(len(graph.equalities))]
    if graph.query is not None:
        items.append(span(MeaningElementKind.QUERY, 0))
    return tuple(sorted(items, key=span_order_key))


def candidate(
    graph: MeaningGraph,
    log_probability: float = 0.0,
    spans: tuple[SourceSpan, ...] | None = None,
    unresolved: tuple[VariableRef, ...] = (),
    diagnostics: tuple[DiagnosticCode, ...] = (),
) -> MeaningCandidate:
    return MeaningCandidate(
        graph,
        log_probability,
        graph_spans(graph) if spans is None else spans,
        unresolved,
        diagnostics,
    )


def storage_order(*candidates: MeaningCandidate) -> tuple[MeaningCandidate, ...]:
    return tuple(
        sorted(
            candidates,
            key=lambda item: (-item.log_probability, graph_canonical_bytes(item.graph)),
        )
    )


def candidate_set(
    *candidates: MeaningCandidate,
    utterances: tuple[str, ...] = ("abcdef",),
    requested_k: int = 4,
) -> MeaningCandidateSet:
    return MeaningCandidateSet(utterances, requested_k, storage_order(*candidates))


def plain_graph(owner: str = "c0", owned: str = "c1") -> MeaningGraph:
    return MeaningGraph((literal("owns", owner=const(owner), owned=const(owned)),), (), (), None)


def possession_graph(
    names: tuple[str, str, str] = ("c0", "v0", "v1"),
    swap_owner: bool = False,
    swap_name: bool = False,
) -> MeaningGraph:
    owner_name, join_name, target_name = names
    owner = const(owner_name)
    join = var(join_name)
    target = var(target_name)
    if swap_owner:
        possession = literal("owns", owner=join, owned=owner)
    else:
        possession = literal("owns", owner=owner, owned=join)
    if swap_name:
        naming = literal("name_of", entity=target, name=join)
    else:
        naming = literal("name_of", entity=join, name=target)
    return MeaningGraph((possession,), (), (join,), FillerIntent(naming, target))


def relative_clause_graph(
    swap_inspected: bool = False,
    swap_requires: bool = False,
    polarity: Polarity = Polarity.POSITIVE,
) -> MeaningGraph:
    agent = const("c0")
    join = var("v0")
    target = var("v1")
    if swap_inspected:
        inspection = literal("inspected", agent=join, target=agent)
    else:
        inspection = literal("inspected", agent=agent, target=join)
    if swap_requires:
        requirement = literal("requires", polarity, subject=target, action=join)
    else:
        requirement = literal("requires", polarity, subject=join, action=target)
    return MeaningGraph((inspection,), (), (join,), FillerIntent(requirement, target))


def unresolved_graph(name: str = "v5") -> MeaningGraph:
    return MeaningGraph((literal("owns", owner=const("c0"), owned=var(name)),), (), (), None)


def rename_key(value: object, mapping: dict[str, str]) -> object:
    if isinstance(value, tuple):
        return tuple(rename_key(item, mapping) for item in value)
    if isinstance(value, str):
        return mapping.get(value, value)
    return value


def test_literal_and_equality_enumeration_does_not_change_the_graph() -> None:
    first = literal("owns", owner=const("c0"), owned=const("c1"))
    second = literal("owns", owner=const("c2"), owned=const("c3"))
    left = TypedEquality(const("c4"), const("c5"))
    right = TypedEquality(const("c6"), const("c7"))
    forward = MeaningGraph((first, second), (left, right), (), None)
    backward = MeaningGraph((second, first), (right, left), (), None)
    assert forward == backward
    assert meaning_graph_key(forward) == meaning_graph_key(backward)
    assert meaning_graph_sha256(forward) == meaning_graph_sha256(backward)


def test_equality_is_reconstructed_in_canonical_term_order() -> None:
    forward = MeaningGraph((), (TypedEquality(const("c1"), const("c0")),), (), None)
    backward = MeaningGraph((), (TypedEquality(const("c0"), const("c1")),), (), None)
    assert forward == backward
    assert forward.equalities[0].left == const("c0")
    assert forward.equalities[0].right == const("c1")


def test_reordering_role_bound_siblings_does_not_change_the_graph() -> None:
    signature = PredicateSignature(
        PredicateId("owns"),
        (RoleSpec(RoleId("owner"), SORT, True), RoleSpec(RoleId("owned"), SORT, True)),
    )
    forward = Literal(
        Atom(signature, (Binding(RoleId("owner"), const("c0")), Binding(RoleId("owned"), const("c1")))),
        Polarity.POSITIVE,
    )
    backward = Literal(
        Atom(signature, (Binding(RoleId("owned"), const("c1")), Binding(RoleId("owner"), const("c0")))),
        Polarity.POSITIVE,
    )
    assert MeaningGraph((forward,), (), (), None) == MeaningGraph((backward,), (), (), None)
    assert meaning_graph_key(MeaningGraph((forward,), (), (), None)) == meaning_graph_key(
        MeaningGraph((backward,), (), (), None)
    )


def test_swapped_directed_role_pairs_produce_different_graphs() -> None:
    straight = plain_graph("c0", "c1")
    swapped = plain_graph("c1", "c0")
    assert straight != swapped
    assert meaning_graph_key(straight) != meaning_graph_key(swapped)
    assert meaning_graph_sha256(straight) != meaning_graph_sha256(swapped)


def test_positive_and_negative_literals_differ() -> None:
    positive = MeaningGraph((literal("owns", owner=const("c0"), owned=const("c1")),), (), (), None)
    negative = MeaningGraph(
        (literal("owns", Polarity.NEGATIVE, owner=const("c0"), owned=const("c1")),), (), (), None
    )
    assert positive != negative
    assert meaning_graph_key(positive) != meaning_graph_key(negative)


def test_possession_path_fixture_is_ordered_and_directional() -> None:
    graph = possession_graph()
    assert graph.literals == (literal("owns", owner=const("c0"), owned=var("v0")),)
    assert graph.local_variables == (var("v0"),)
    assert isinstance(graph.query, FillerIntent)
    assert graph.query.literal == literal("name_of", entity=var("v0"), name=var("v1"))
    assert graph.query.target == var("v1")
    base = meaning_graph_key(graph)
    assert base != meaning_graph_key(possession_graph(swap_owner=True))
    assert base != meaning_graph_key(possession_graph(swap_name=True))


def test_relative_clause_fixture_is_ordered_and_directional() -> None:
    graph = relative_clause_graph()
    assert graph.literals == (literal("inspected", agent=const("c0"), target=var("v0")),)
    assert graph.local_variables == (var("v0"),)
    assert isinstance(graph.query, FillerIntent)
    assert graph.query.literal == literal("requires", subject=var("v0"), action=var("v1"))
    assert graph.query.target == var("v1")
    base = meaning_graph_key(graph)
    assert base != meaning_graph_key(relative_clause_graph(swap_inspected=True))
    assert base != meaning_graph_key(relative_clause_graph(swap_requires=True))


def test_truth_intent_polarity_is_preserved() -> None:
    body = literal("owns", owner=const("c0"), owned=const("c1"))
    negated = literal("owns", Polarity.NEGATIVE, owner=const("c0"), owned=const("c1"))
    positive = MeaningGraph((), (), (), TruthIntent(body))
    negative = MeaningGraph((), (), (), TruthIntent(negated))
    assert positive != negative
    assert meaning_graph_key(positive) != meaning_graph_key(negative)


def test_filler_intent_polarity_is_preserved() -> None:
    positive = relative_clause_graph()
    negative = relative_clause_graph(polarity=Polarity.NEGATIVE)
    assert positive != negative
    assert meaning_graph_key(positive) != meaning_graph_key(negative)


def test_filler_target_is_excluded_from_unresolved_references() -> None:
    graph = possession_graph()
    value = candidate(graph)
    assert value.unresolved_variables == ()
    with pytest.raises(MeaningValidationError):
        candidate(graph, unresolved=(var("v1"),), diagnostics=(DiagnosticCode.UNRESOLVED_REFERENCE,))


def test_local_variables_must_occur_at_least_twice() -> None:
    body = literal("owns", owner=const("c0"), owned=var("v0"))
    with pytest.raises(MeaningValidationError):
        MeaningGraph((body,), (), (var("v0"),), None)


def test_local_variables_must_be_unique_and_canonically_ordered() -> None:
    first = literal("linked", left=var("v1"), right=var("v0"))
    second = literal("paired", left=var("v0"), right=var("v1"))
    assert MeaningGraph((first, second), (), (var("v0"), var("v1")), None).local_variables == (
        var("v0"),
        var("v1"),
    )
    with pytest.raises(MeaningValidationError):
        MeaningGraph((first, second), (), (var("v1"), var("v0")), None)
    with pytest.raises(MeaningValidationError):
        MeaningGraph((first, second), (), (var("v0"), var("v0")), None)


def test_filler_target_may_not_be_declared_local() -> None:
    body = literal("owns", owner=const("c0"), owned=var("v1"))
    query = FillerIntent(literal("name_of", entity=const("c0"), name=var("v1")), var("v1"))
    with pytest.raises(MeaningValidationError):
        MeaningGraph((body,), (), (var("v1"),), query)


def test_unresolved_tuple_must_equal_the_derived_expectation() -> None:
    graph = MeaningGraph(
        (literal("owns", owner=const("c0"), owned=var("v3")), literal("holds", item=var("v2"))),
        (),
        (),
        None,
    )
    diagnostics = (DiagnosticCode.UNRESOLVED_REFERENCE,)
    value = candidate(graph, unresolved=(var("v2"), var("v3")), diagnostics=diagnostics)
    assert value.unresolved_variables == (var("v2"), var("v3"))
    with pytest.raises(MeaningValidationError):
        candidate(graph, unresolved=(var("v3"), var("v2")), diagnostics=diagnostics)
    with pytest.raises(MeaningValidationError):
        candidate(graph, unresolved=(var("v2"),), diagnostics=diagnostics)
    with pytest.raises(MeaningValidationError):
        candidate(graph, unresolved=(), diagnostics=())


def test_every_non_target_non_local_variable_appears_once_in_the_unresolved_tuple() -> None:
    graph = MeaningGraph(
        (literal("owns", owner=const("c0"), owned=var("v0")), literal("holds", item=var("v0"))),
        (),
        (var("v0"),),
        FillerIntent(literal("name_of", entity=var("v4"), name=var("v9")), var("v9")),
    )
    value = candidate(graph, unresolved=(var("v4"),), diagnostics=(DiagnosticCode.UNRESOLVED_REFERENCE,))
    assert value.unresolved_variables == (var("v4"),)


def test_conflicting_variable_sorts_fail_closed() -> None:
    first = literal("owns", owner=const("c0"), owned=var("v0"))
    second = Literal(
        Atom(
            PredicateSignature(PredicateId("holds"), (RoleSpec(RoleId("item"), OTHER_SORT, True),)),
            (Binding(RoleId("item"), var("v0", OTHER_SORT)),),
        ),
        Polarity.POSITIVE,
    )
    with pytest.raises(MeaningValidationError):
        MeaningGraph((first, second), (), (), None)


def test_conflicting_symbol_sorts_fail_closed() -> None:
    first = literal("owns", owner=const("c0"), owned=const("c1"))
    second = Literal(
        Atom(
            PredicateSignature(PredicateId("holds"), (RoleSpec(RoleId("item"), OTHER_SORT, True),)),
            (Binding(RoleId("item"), const("c0", OTHER_SORT)),),
        ),
        Polarity.POSITIVE,
    )
    with pytest.raises(MeaningValidationError):
        MeaningGraph((first, second), (), (), None)


def test_conflicting_predicate_signatures_fail_closed() -> None:
    first = literal("owns", owner=const("c0"), owned=const("c1"))
    second = Literal(
        Atom(
            PredicateSignature(
                PredicateId("owns"),
                (RoleSpec(RoleId("owner"), SORT, True), RoleSpec(RoleId("owned"), SORT, False)),
            ),
            (Binding(RoleId("owner"), const("c2")), Binding(RoleId("owned"), const("c3"))),
        ),
        Polarity.POSITIVE,
    )
    with pytest.raises(MeaningValidationError):
        MeaningGraph((first, second), (), (), None)


def test_unresolved_references_require_a_reference_diagnostic() -> None:
    graph = unresolved_graph()
    assert candidate(graph, unresolved=(var("v5"),), diagnostics=(DiagnosticCode.UNRESOLVED_REFERENCE,))
    assert candidate(graph, unresolved=(var("v5"),), diagnostics=(DiagnosticCode.AMBIGUOUS_REFERENCE,))
    with pytest.raises(MeaningValidationError):
        candidate(graph, unresolved=(var("v5"),), diagnostics=(DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE,))
    with pytest.raises(MeaningValidationError):
        candidate(graph, unresolved=(var("v5"),), diagnostics=())


def test_diagnostics_are_unique_and_enum_value_ordered() -> None:
    graph = plain_graph()
    assert candidate(
        graph,
        diagnostics=(DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE, DiagnosticCode.TRUNCATED_NBEST),
    )
    with pytest.raises(MeaningValidationError):
        candidate(
            graph,
            diagnostics=(DiagnosticCode.TRUNCATED_NBEST, DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE),
        )
    with pytest.raises(MeaningValidationError):
        candidate(graph, diagnostics=(DiagnosticCode.TRUNCATED_NBEST, DiagnosticCode.TRUNCATED_NBEST))


def test_spans_use_half_open_code_point_indexes_bounded_by_the_utterance() -> None:
    utterance = "x\U0001F600y"
    assert len(utterance) == 3
    assert len(utterance.encode("utf-8")) == 6
    graph = plain_graph()
    inside = candidate(graph, spans=(span(MeaningElementKind.LITERAL, 0, 0, 1, 2),))
    assert MeaningCandidateSet((utterance,), 4, (inside,)).utterances == (utterance,)
    beyond = candidate(graph, spans=(span(MeaningElementKind.LITERAL, 0, 0, 1, 4),))
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet((utterance,), 4, (beyond,))
    foreign = candidate(graph, spans=(span(MeaningElementKind.LITERAL, 0, 1, 0, 1),))
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet((utterance,), 4, (foreign,))


def test_overlapping_spans_remain_legal_for_nested_constructions() -> None:
    graph = possession_graph()
    spans = tuple(
        sorted(
            (
                span(MeaningElementKind.LITERAL, 0, 0, 0, 4),
                span(MeaningElementKind.QUERY, 0, 0, 2, 6),
            ),
            key=span_order_key,
        )
    )
    value = MeaningCandidateSet(("abcdef",), 4, (candidate(graph, spans=spans),))
    assert value.candidates[0].source_spans == spans


def test_requested_k_boundary_values_are_accepted() -> None:
    assert MeaningCandidateSet(("abcdef",), 1, (candidate(plain_graph()),)).requested_k == 1
    assert MeaningCandidateSet(("abcdef",), 8, (candidate(plain_graph()),)).requested_k == 8


def test_blank_selected_substrings_fail_closed() -> None:
    graph = plain_graph()
    blank = candidate(graph, spans=(span(MeaningElementKind.LITERAL, 0, 0, 1, 3),))
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(("a  b",), 4, (blank,))


def test_every_graph_element_requires_at_least_one_targeted_span() -> None:
    graph = possession_graph()
    with pytest.raises(MeaningValidationError):
        MeaningCandidate(graph, 0.0, (span(MeaningElementKind.LITERAL, 0),), (), ())
    with pytest.raises(MeaningValidationError):
        MeaningCandidate(graph, 0.0, (span(MeaningElementKind.QUERY, 0),), (), ())


def test_orphan_and_out_of_range_element_references_fail_closed() -> None:
    graph = plain_graph()
    with pytest.raises(MeaningValidationError):
        candidate(graph, spans=(span(MeaningElementKind.LITERAL, 0), span(MeaningElementKind.LITERAL, 1)))
    with pytest.raises(MeaningValidationError):
        candidate(graph, spans=(span(MeaningElementKind.LITERAL, 0), span(MeaningElementKind.QUERY, 0)))
    with pytest.raises(MeaningValidationError):
        candidate(graph, spans=(span(MeaningElementKind.EQUALITY, 0), span(MeaningElementKind.LITERAL, 0)))
    query_graph = possession_graph()
    with pytest.raises(MeaningValidationError):
        candidate(
            query_graph,
            spans=(
                span(MeaningElementKind.LITERAL, 0),
                span(MeaningElementKind.QUERY, 0),
                span(MeaningElementKind.QUERY, 1),
            ),
        )


def test_spans_must_be_unique_and_ascending_and_non_empty() -> None:
    graph = plain_graph()
    with pytest.raises(SourceSpanError):
        MeaningCandidate(graph, 0.0, (), (), ())
    duplicated = (span(MeaningElementKind.LITERAL, 0), span(MeaningElementKind.LITERAL, 0))
    with pytest.raises(SourceSpanError):
        MeaningCandidate(graph, 0.0, duplicated, (), ())
    descending = (
        span(MeaningElementKind.LITERAL, 0, 0, 2, 3),
        span(MeaningElementKind.LITERAL, 0, 0, 0, 1),
    )
    with pytest.raises(SourceSpanError):
        MeaningCandidate(graph, 0.0, descending, (), ())


def test_log_probability_scalar_rules() -> None:
    graph = plain_graph()
    with pytest.raises(TypeError):
        candidate(graph, log_probability=0)
    with pytest.raises(CandidateSetError):
        candidate(graph, log_probability=float("nan"))
    with pytest.raises(CandidateSetError):
        candidate(graph, log_probability=float("-inf"))
    with pytest.raises(CandidateSetError):
        candidate(graph, log_probability=0.5)
    with pytest.raises(CandidateSetError):
        candidate(graph, log_probability=-0.0)


def test_candidate_probabilities_must_be_normalized_without_coercion() -> None:
    half = math.log(0.5)
    first = candidate(plain_graph("c0", "c1"), half)
    second = candidate(plain_graph("c2", "c3"), half)
    value = candidate_set(first, second)
    assert math.isclose(math.exp(value.candidates[0].log_probability), 0.5)
    unnormalized = candidate(plain_graph("c2", "c3"), 0.0)
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(("abcdef",), 4, storage_order(candidate(plain_graph("c0", "c1"), 0.0), unnormalized))


def test_single_candidate_uses_exactly_positive_zero() -> None:
    assert candidate_set(candidate(plain_graph())).candidates[0].log_probability == 0.0
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(("abcdef",), 4, (candidate(plain_graph(), -1e-15),))


def test_exact_top_tie_yields_no_best_candidate() -> None:
    half = math.log(0.5)
    tied = candidate_set(candidate(plain_graph("c0", "c1"), half), candidate(plain_graph("c2", "c3"), half))
    assert tied.best_candidate is None
    assert tied.route is BoundaryRoute.CLARIFICATION
    assert tied.clarification_reasons == (ClarificationReason.EXACT_TOP_TIE,)
    ranked = candidate_set(
        candidate(plain_graph("c0", "c1"), math.log(0.75)),
        candidate(plain_graph("c2", "c3"), math.log(0.25)),
    )
    assert ranked.best_candidate is ranked.candidates[0]
    assert ranked.route is BoundaryRoute.READY
    assert ranked.clarification_reasons == ()


def test_route_precedence_is_structural() -> None:
    ready = candidate_set(candidate(plain_graph()))
    assert ready.route is BoundaryRoute.READY

    truncated = candidate_set(candidate(plain_graph(), diagnostics=(DiagnosticCode.TRUNCATED_NBEST,)))
    assert truncated.route is BoundaryRoute.INCOMPLETE_SEARCH
    assert truncated.clarification_reasons == (ClarificationReason.TRUNCATED_NBEST,)

    half = math.log(0.5)
    tied_and_truncated = candidate_set(
        candidate(plain_graph("c0", "c1"), half, diagnostics=(DiagnosticCode.TRUNCATED_NBEST,)),
        candidate(plain_graph("c2", "c3"), half, diagnostics=(DiagnosticCode.TRUNCATED_NBEST,)),
    )
    assert tied_and_truncated.route is BoundaryRoute.INCOMPLETE_SEARCH
    assert tied_and_truncated.clarification_reasons == (ClarificationReason.TRUNCATED_NBEST,)

    unresolved = candidate_set(
        candidate(
            unresolved_graph(),
            unresolved=(var("v5"),),
            diagnostics=(DiagnosticCode.UNRESOLVED_REFERENCE,),
        )
    )
    assert unresolved.route is BoundaryRoute.CLARIFICATION
    assert unresolved.clarification_reasons == (ClarificationReason.UNRESOLVED_REFERENCE,)

    ambiguous = candidate_set(
        candidate(plain_graph(), diagnostics=(DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE,))
    )
    assert ambiguous.route is BoundaryRoute.CLARIFICATION
    assert ambiguous.clarification_reasons == (ClarificationReason.AMBIGUOUS_PARTICLE_ROLE,)


def test_clarification_reasons_are_unique_and_value_ordered() -> None:
    half = math.log(0.5)
    value = candidate_set(
        candidate(
            unresolved_graph("v5"),
            half,
            unresolved=(var("v5"),),
            diagnostics=(DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE, DiagnosticCode.UNRESOLVED_REFERENCE),
        ),
        candidate(
            unresolved_graph("v6"),
            half,
            unresolved=(var("v6"),),
            diagnostics=(DiagnosticCode.AMBIGUOUS_REFERENCE,),
        ),
    )
    assert value.clarification_reasons == (
        ClarificationReason.AMBIGUOUS_PARTICLE_ROLE,
        ClarificationReason.AMBIGUOUS_REFERENCE,
        ClarificationReason.EXACT_TOP_TIE,
        ClarificationReason.UNRESOLVED_REFERENCE,
    )


def test_candidate_set_structural_failures() -> None:
    half = math.log(0.5)
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet((), 4, (candidate(plain_graph()),))
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet((" \t",), 4, (candidate(plain_graph()),))
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(("abcdef",), 0, (candidate(plain_graph()),))
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(("abcdef",), 9, (candidate(plain_graph()),))
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(("abcdef",), 4, ())
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(
            ("abcdef",),
            1,
            storage_order(
                candidate(plain_graph("c0", "c1"), half), candidate(plain_graph("c2", "c3"), half)
            ),
        )
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(
            ("abcdef",),
            4,
            (candidate(plain_graph("c0", "c1"), half), candidate(plain_graph("c0", "c1"), half)),
        )
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(
            ("abcdef",),
            4,
            (
                candidate(plain_graph("c2", "c3"), math.log(0.25)),
                candidate(plain_graph("c0", "c1"), math.log(0.75)),
            ),
        )


def test_truncation_must_be_consistent_across_the_whole_set() -> None:
    half = math.log(0.5)
    with pytest.raises(CandidateSetError):
        MeaningCandidateSet(
            ("abcdef",),
            4,
            storage_order(
                candidate(plain_graph("c0", "c1"), half, diagnostics=(DiagnosticCode.TRUNCATED_NBEST,)),
                candidate(plain_graph("c2", "c3"), half),
            ),
        )


def test_storage_order_breaks_exact_ties_by_canonical_graph_bytes() -> None:
    half = math.log(0.5)
    first = candidate(plain_graph("c0", "c1"), half)
    second = candidate(plain_graph("c2", "c3"), half)
    value = candidate_set(first, second)
    keys = [graph_canonical_bytes(item.graph) for item in value.candidates]
    assert keys == sorted(keys)


def test_graph_sha256_is_a_lowercase_digest_of_graph_structure_only() -> None:
    graph = possession_graph()
    digest = meaning_graph_sha256(graph)
    assert len(digest) == 64
    assert digest == digest.lower()
    assert set(digest) <= set("0123456789abcdef")
    plain = candidate(graph)
    annotated = candidate(
        graph,
        spans=tuple(
            sorted(graph_spans(graph) + (span(MeaningElementKind.LITERAL, 0, 0, 2, 3),), key=span_order_key)
        ),
        diagnostics=(DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE,),
    )
    assert meaning_graph_sha256(plain.graph) == meaning_graph_sha256(annotated.graph) == digest
    assert meaning_graph_sha256(possession_graph(swap_owner=True)) != digest


def test_bijective_opaque_rename_preserves_every_structural_assertion() -> None:
    mapping = {"c0": "c9", "v0": "v7", "v1": "v8"}
    original = possession_graph()
    renamed = possession_graph(("c9", "v7", "v8"))
    assert rename_key(meaning_graph_key(original), mapping) == meaning_graph_key(renamed)
    assert meaning_graph_sha256(original) != meaning_graph_sha256(renamed)
    assert renamed.local_variables == (var("v7"),)
    assert candidate(renamed).unresolved_variables == ()
    swapped = possession_graph(("c9", "v7", "v8"), swap_owner=True)
    assert meaning_graph_key(renamed) != meaning_graph_key(swapped)
    assert rename_key(meaning_graph_key(possession_graph(swap_owner=True)), mapping) == meaning_graph_key(
        swapped
    )
