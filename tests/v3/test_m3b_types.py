"""Contract tests for the M3-B typed meaning-candidate value model.

Identifiers here are synthetic and opaque. No Japanese surface form, parser
behaviour, ranking, or truth semantics is exercised by this unit.
"""

from __future__ import annotations

import ast
import dataclasses
import re
from pathlib import Path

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

from kotowake.v3 import semantics
from kotowake.v3.semantics import (
    BoundaryRoute,
    CandidateSetError,
    ClarificationReason,
    DiagnosticCode,
    FillerIntent,
    M3Error,
    MeaningCandidate,
    MeaningCandidateSet,
    MeaningElementKind,
    MeaningElementRef,
    MeaningGraph,
    MeaningSerializationError,
    MeaningValidationError,
    SourceSpan,
    SourceSpanError,
    TruthIntent,
)

SORT = SortId("s0")

EXPECTED_ALL = (
    "M3Error",
    "SourceSpanError",
    "MeaningValidationError",
    "CandidateSetError",
    "MeaningSerializationError",
    "DiagnosticCode",
    "MeaningElementKind",
    "BoundaryRoute",
    "ClarificationReason",
    "MeaningElementRef",
    "SourceSpan",
    "TruthIntent",
    "FillerIntent",
    "MeaningQuery",
    "MeaningGraph",
    "MeaningCandidate",
    "MeaningCandidateSet",
    "meaning_graph_key",
    "meaning_graph_sha256",
    "candidate_set_to_bytes",
    "candidate_set_from_bytes",
)

CJK_PATTERN = re.compile("[぀-ヿ㐀-鿿ｦ-ﾟ]")


def const(name: str) -> ConstantRef:
    return ConstantRef(SymbolId(name), SORT)


def var(name: str) -> VariableRef:
    return VariableRef(VarId(name), SORT)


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


def ordered_spans(*items: SourceSpan) -> tuple[SourceSpan, ...]:
    return tuple(
        sorted(
            items,
            key=lambda item: (
                item.element.kind.value,
                item.element.index,
                item.utterance_index,
                item.start,
                item.end,
            ),
        )
    )


def graph_spans(graph: MeaningGraph) -> tuple[SourceSpan, ...]:
    items = [span(MeaningElementKind.LITERAL, index) for index in range(len(graph.literals))]
    items += [span(MeaningElementKind.EQUALITY, index) for index in range(len(graph.equalities))]
    if graph.query is not None:
        items.append(span(MeaningElementKind.QUERY, 0))
    return ordered_spans(*items)


def simple_graph() -> MeaningGraph:
    return MeaningGraph((literal("owns", owner=const("c0"), owned=const("c1")),), (), (), None)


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


def candidate_set(
    *candidates: MeaningCandidate,
    utterances: tuple[str, ...] = ("abcdef",),
    requested_k: int = 4,
) -> MeaningCandidateSet:
    return MeaningCandidateSet(utterances, requested_k, tuple(candidates))


def test_public_surface_is_exactly_the_contract_tuple() -> None:
    assert semantics.__all__ == EXPECTED_ALL
    for name in EXPECTED_ALL:
        assert hasattr(semantics, name)


def test_exception_hierarchy_is_fixed() -> None:
    assert M3Error.__bases__ == (ValueError,)
    for error in (
        SourceSpanError,
        MeaningValidationError,
        CandidateSetError,
        MeaningSerializationError,
    ):
        assert error.__bases__ == (M3Error,)


def test_enum_members_and_values_are_fixed() -> None:
    assert {item.name: item.value for item in MeaningElementKind} == {
        "EQUALITY": "equality",
        "LITERAL": "literal",
        "QUERY": "query",
    }
    assert {item.name: item.value for item in DiagnosticCode} == {
        "AMBIGUOUS_PARTICLE_ROLE": "ambiguous_particle_role",
        "AMBIGUOUS_REFERENCE": "ambiguous_reference",
        "TRUNCATED_NBEST": "truncated_nbest",
        "UNRESOLVED_REFERENCE": "unresolved_reference",
    }
    assert {item.name: item.value for item in BoundaryRoute} == {
        "CLARIFICATION": "clarification",
        "INCOMPLETE_SEARCH": "incomplete_search",
        "READY": "ready",
    }
    assert {item.name: item.value for item in ClarificationReason} == {
        "AMBIGUOUS_PARTICLE_ROLE": "ambiguous_particle_role",
        "AMBIGUOUS_REFERENCE": "ambiguous_reference",
        "EXACT_TOP_TIE": "exact_top_tie",
        "TRUNCATED_NBEST": "truncated_nbest",
        "UNRESOLVED_REFERENCE": "unresolved_reference",
    }


@pytest.mark.parametrize(
    "value",
    [
        MeaningElementRef(MeaningElementKind.LITERAL, 0),
        span(MeaningElementKind.LITERAL, 0),
        TruthIntent(literal("owns", owner=const("c0"), owned=const("c1"))),
        FillerIntent(literal("owns", owner=const("c0"), owned=var("v1")), var("v1")),
        simple_graph(),
        candidate(simple_graph()),
        candidate_set(candidate(simple_graph())),
    ],
)
def test_values_are_frozen_and_slotted(value: object) -> None:
    assert dataclasses.is_dataclass(value)
    assert not hasattr(value, "__dict__")
    field_name = dataclasses.fields(value)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, field_name, None)


def test_declared_field_names_are_exactly_the_contract_fields() -> None:
    def names(value: object) -> tuple[str, ...]:
        return tuple(field.name for field in dataclasses.fields(value))

    assert names(MeaningElementRef) == ("kind", "index")
    assert names(SourceSpan) == ("element", "utterance_index", "start", "end")
    assert names(TruthIntent) == ("literal",)
    assert names(FillerIntent) == ("literal", "target")
    assert names(MeaningGraph) == ("literals", "equalities", "local_variables", "query")
    assert names(MeaningCandidate) == (
        "graph",
        "log_probability",
        "source_spans",
        "unresolved_variables",
        "diagnostics",
    )
    assert names(MeaningCandidateSet) == ("utterances", "requested_k", "candidates")


def test_only_declared_derived_properties_exist_on_the_candidate_set() -> None:
    derived = {name for name, value in vars(MeaningCandidateSet).items() if isinstance(value, property)}
    assert derived == {"best_candidate", "route", "clarification_reasons"}


def test_element_reference_rejects_wrong_types_and_negative_index() -> None:
    with pytest.raises(TypeError):
        MeaningElementRef("literal", 0)
    with pytest.raises(TypeError):
        MeaningElementRef(MeaningElementKind.LITERAL, True)
    with pytest.raises(TypeError):
        MeaningElementRef(MeaningElementKind.LITERAL, 0.0)
    with pytest.raises(SourceSpanError):
        MeaningElementRef(MeaningElementKind.LITERAL, -1)


def test_source_span_rejects_wrong_types_and_invalid_static_coordinates() -> None:
    element = MeaningElementRef(MeaningElementKind.LITERAL, 0)
    with pytest.raises(TypeError):
        SourceSpan(("literal", 0), 0, 0, 1)
    with pytest.raises(TypeError):
        SourceSpan(element, 0, 0, True)
    with pytest.raises(SourceSpanError):
        SourceSpan(element, -1, 0, 1)
    with pytest.raises(SourceSpanError):
        SourceSpan(element, 0, -1, 1)
    with pytest.raises(SourceSpanError):
        SourceSpan(element, 0, 2, 2)
    with pytest.raises(SourceSpanError):
        SourceSpan(element, 0, 3, 2)


def test_query_intents_reject_wrong_wrappers() -> None:
    body = literal("owns", owner=const("c0"), owned=var("v1"))
    with pytest.raises(TypeError):
        TruthIntent(body.atom)
    with pytest.raises(TypeError):
        FillerIntent(body, VarId("v1"))
    with pytest.raises(TypeError):
        FillerIntent(body.atom, var("v1"))


def test_filler_target_must_occur_in_exactly_one_binding() -> None:
    body = literal("owns", owner=const("c0"), owned=var("v1"))
    with pytest.raises(MeaningValidationError):
        FillerIntent(body, var("v9"))
    doubled = literal("owns", owner=var("v1"), owned=var("v1"))
    with pytest.raises(MeaningValidationError):
        FillerIntent(doubled, var("v1"))


def test_graph_collection_fields_accept_tuples_only() -> None:
    body = literal("owns", owner=const("c0"), owned=const("c1"))
    with pytest.raises(TypeError):
        MeaningGraph([body], (), (), None)
    with pytest.raises(TypeError):
        MeaningGraph((body,), [], (), None)
    with pytest.raises(TypeError):
        MeaningGraph((body,), (), [], None)


def test_graph_rejects_wrong_wrappers_in_tuple_fields() -> None:
    body = literal("owns", owner=const("c0"), owned=const("c1"))
    with pytest.raises(TypeError):
        MeaningGraph((body.atom,), (), (), None)
    with pytest.raises(TypeError):
        MeaningGraph((body,), (const("c0"),), (), None)
    with pytest.raises(TypeError):
        MeaningGraph((body,), (), (const("c0"),), None)
    with pytest.raises(TypeError):
        MeaningGraph((body,), (), (), body)


def test_graph_requires_at_least_one_element() -> None:
    with pytest.raises(MeaningValidationError):
        MeaningGraph((), (), (), None)


def test_graph_rejects_duplicate_literals_and_equalities() -> None:
    body = literal("owns", owner=const("c0"), owned=const("c1"))
    with pytest.raises(MeaningValidationError):
        MeaningGraph((body, body), (), (), None)
    equality = TypedEquality(const("c0"), const("c1"))
    reversed_equality = TypedEquality(const("c1"), const("c0"))
    with pytest.raises(MeaningValidationError):
        MeaningGraph((body,), (equality, reversed_equality), (), None)


def test_candidate_collection_fields_accept_tuples_only() -> None:
    graph = simple_graph()
    spans = graph_spans(graph)
    with pytest.raises(TypeError):
        MeaningCandidate(graph, 0.0, list(spans), (), ())
    with pytest.raises(TypeError):
        MeaningCandidate(graph, 0.0, spans, [], ())
    with pytest.raises(TypeError):
        MeaningCandidate(graph, 0.0, spans, (), [])
    with pytest.raises(TypeError):
        MeaningCandidate(graph, 0, spans, (), ())
    with pytest.raises(TypeError):
        MeaningCandidate(graph.literals, 0.0, spans, (), ())


def test_candidate_set_fields_accept_exact_builtin_types_only() -> None:
    value = candidate(simple_graph())
    with pytest.raises(TypeError):
        MeaningCandidateSet(["abcdef"], 4, (value,))
    with pytest.raises(TypeError):
        MeaningCandidateSet(("abcdef",), True, (value,))
    with pytest.raises(TypeError):
        MeaningCandidateSet(("abcdef",), 4, [value])
    with pytest.raises(TypeError):
        MeaningCandidateSet(("abcdef",), 4, (value.graph,))


def test_source_files_respect_the_declared_import_boundary() -> None:
    allowed_core_names = {
        "Atom",
        "Binding",
        "ConstantRef",
        "Literal",
        "Polarity",
        "PredicateId",
        "PredicateSignature",
        "RoleId",
        "RoleSpec",
        "SortId",
        "SymbolId",
        "TypedEquality",
        "VarId",
        "VariableRef",
    }
    allowed_modules = {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "hashlib",
        "json",
        "math",
        "typing",
        "kotowake.v3.core.types",
        "kotowake.v3.semantics.types",
        "kotowake.v3.semantics.validation",
        "kotowake.v3.semantics.serialization",
    }
    package = Path(semantics.__file__).parent
    sources = sorted(package.glob("*.py"))
    assert {path.name for path in sources} == {
        "__init__.py",
        "serialization.py",
        "types.py",
        "validation.py",
    }
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert not CJK_PATTERN.search(text), path.name
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name in allowed_modules, (path.name, alias.name)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, path.name
                assert node.module in allowed_modules, (path.name, node.module)
                if node.module == "kotowake.v3.core.types":
                    for alias in node.names:
                        assert alias.name in allowed_core_names, (path.name, alias.name)
