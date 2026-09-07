"""Canonical serialization and fail-closed decoding tests for M3-B."""

from __future__ import annotations

import copy
import json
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
    CandidateSetError,
    DiagnosticCode,
    FillerIntent,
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
    candidate_set_from_bytes,
    candidate_set_to_bytes,
    meaning_graph_sha256,
)
from kotowake.v3.semantics.serialization import graph_canonical_bytes

SORT = SortId("s0")
UTTERANCES = ("abcdef", "gh\U0001F600")
SCHEMA = "v3-m3-candidates.1"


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


def possession_graph() -> MeaningGraph:
    naming = literal("name_of", entity=var("v0"), name=var("v1"))
    return MeaningGraph(
        (literal("owns", owner=const("c0"), owned=var("v0")),),
        (),
        (var("v0"),),
        FillerIntent(naming, var("v1")),
    )


def mixed_graph() -> MeaningGraph:
    return MeaningGraph(
        (literal("owns", Polarity.NEGATIVE, owner=const("c0"), owned=var("v5")),),
        (TypedEquality(const("c1"), const("c0")),),
        (),
        TruthIntent(literal("holds", item=const("c1"))),
    )


def possession_candidate(log_probability: float = 0.0) -> MeaningCandidate:
    return MeaningCandidate(
        possession_graph(),
        log_probability,
        (span(MeaningElementKind.LITERAL, 0), span(MeaningElementKind.QUERY, 0, 1, 0, 2)),
        (),
        (),
    )


def mixed_candidate(log_probability: float = 0.0) -> MeaningCandidate:
    return MeaningCandidate(
        mixed_graph(),
        log_probability,
        (
            span(MeaningElementKind.EQUALITY, 0),
            span(MeaningElementKind.LITERAL, 0),
            span(MeaningElementKind.QUERY, 0, 1, 0, 2),
        ),
        (var("v5"),),
        (DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE, DiagnosticCode.UNRESOLVED_REFERENCE),
    )


def single_set() -> MeaningCandidateSet:
    return MeaningCandidateSet(UTTERANCES, 1, (possession_candidate(),))


def paired_set() -> MeaningCandidateSet:
    half = math.log(0.5)
    candidates = sorted(
        (possession_candidate(half), mixed_candidate(half)),
        key=lambda item: (-item.log_probability, graph_canonical_bytes(item.graph)),
    )
    return MeaningCandidateSet(UTTERANCES, 4, tuple(candidates))


def document_of(value: MeaningCandidateSet) -> dict:
    return json.loads(candidate_set_to_bytes(value).decode("utf-8"))


def encode_document(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def test_canonical_bytes_are_deterministic_ascii_and_untrimmed() -> None:
    value = paired_set()
    first = candidate_set_to_bytes(value)
    second = candidate_set_to_bytes(paired_set())
    assert first == second
    assert first == first.decode("ascii").encode("ascii")
    assert not first.startswith(b"\xef\xbb\xbf")
    assert not first.endswith(b"\n")
    assert first.strip() == first
    assert b", " not in first
    assert b'": ' not in first


def test_round_trip_is_value_and_byte_identical() -> None:
    for value in (single_set(), paired_set()):
        data = candidate_set_to_bytes(value)
        restored = candidate_set_from_bytes(data)
        assert restored == value
        assert candidate_set_to_bytes(restored) == data


def test_round_trip_preserves_text_and_derived_boundary_state() -> None:
    value = paired_set()
    restored = candidate_set_from_bytes(candidate_set_to_bytes(value))
    assert restored.utterances == UTTERANCES
    assert restored.utterances[1] == "gh\U0001F600"
    assert restored.route is value.route
    assert restored.clarification_reasons == value.clarification_reasons
    assert restored.best_candidate == value.best_candidate
    assert [meaning_graph_sha256(item.graph) for item in restored.candidates] == [
        meaning_graph_sha256(item.graph) for item in value.candidates
    ]


def test_derived_boundary_state_is_not_serialized() -> None:
    document = document_of(paired_set())
    text = json.dumps(document)
    assert "route" not in text
    assert "clarification" not in text
    assert "best_candidate" not in text


def test_document_shape_is_exact() -> None:
    document = document_of(single_set())
    assert set(document) == {"schema", "utterances", "requested_k", "candidates"}
    assert document["schema"] == SCHEMA
    assert document["utterances"] == list(UTTERANCES)
    assert document["requested_k"] == 1

    candidate_document = document["candidates"][0]
    assert set(candidate_document) == {
        "graph",
        "log_probability",
        "source_spans",
        "unresolved_variables",
        "diagnostics",
    }
    assert candidate_document["log_probability"] == (0.0).hex()
    assert candidate_document["unresolved_variables"] == []
    assert candidate_document["diagnostics"] == []

    graph_document = candidate_document["graph"]
    assert set(graph_document) == {"literals", "equalities", "local_variables", "query"}
    assert graph_document["equalities"] == []
    assert graph_document["local_variables"] == [
        {"type": "VariableRef", "id": {"type": "VarId", "value": "v0"}, "sort": {"type": "SortId", "value": "s0"}}
    ]

    literal_document = graph_document["literals"][0]
    assert set(literal_document) == {"atom", "polarity"}
    assert literal_document["polarity"] == "positive"

    atom_document = literal_document["atom"]
    assert set(atom_document) == {"signature", "bindings"}
    signature_document = atom_document["signature"]
    assert set(signature_document) == {"id", "roles"}
    assert signature_document["id"] == {"type": "PredicateId", "value": "owns"}
    assert [role["id"]["value"] for role in signature_document["roles"]] == ["owned", "owner"]
    assert set(signature_document["roles"][0]) == {"id", "sort", "required"}
    assert signature_document["roles"][0]["required"] is True

    binding_document = atom_document["bindings"][0]
    assert set(binding_document) == {"role", "term"}
    assert binding_document["role"] == {"type": "RoleId", "value": "owned"}
    assert binding_document["term"]["type"] == "VariableRef"
    assert binding_document["term"]["id"] == {"type": "VarId", "value": "v0"}

    query_document = graph_document["query"]
    assert set(query_document) == {"kind", "literal", "target"}
    assert query_document["kind"] == "filler"
    assert query_document["target"] == {
        "type": "VariableRef",
        "id": {"type": "VarId", "value": "v1"},
        "sort": {"type": "SortId", "value": "s0"},
    }

    span_document = candidate_document["source_spans"][0]
    assert set(span_document) == {"element", "utterance_index", "start", "end"}
    assert span_document["element"] == {"kind": "literal", "index": 0}


def test_truth_query_document_shape_is_exact() -> None:
    document = document_of(paired_set())
    queries = [item["graph"]["query"] for item in document["candidates"]]
    truth = [item for item in queries if item["kind"] == "truth"]
    assert len(truth) == 1
    assert set(truth[0]) == {"kind", "literal"}
    equalities = [item["graph"]["equalities"] for item in document["candidates"] if item["graph"]["equalities"]]
    assert set(equalities[0][0]) == {"left", "right"}
    assert equalities[0][0]["left"]["id"]["value"] == "c0"
    assert equalities[0][0]["right"]["id"]["value"] == "c1"


def test_encoder_rejects_wrong_argument_types() -> None:
    with pytest.raises(TypeError):
        candidate_set_to_bytes(single_set().candidates[0])
    with pytest.raises(TypeError):
        candidate_set_to_bytes(None)


def test_decoder_rejects_wrong_argument_types() -> None:
    with pytest.raises(TypeError):
        candidate_set_from_bytes(candidate_set_to_bytes(single_set()).decode("utf-8"))
    with pytest.raises(TypeError):
        candidate_set_from_bytes(None)


def test_decoder_rejects_byte_order_mark_and_surrounding_whitespace() -> None:
    data = candidate_set_to_bytes(single_set())
    for broken in (b"\xef\xbb\xbf" + data, b" " + data, data + b" ", data + b"\n", data + b"\r\n"):
        with pytest.raises(MeaningSerializationError):
            candidate_set_from_bytes(broken)


def test_decoder_rejects_invalid_utf8_and_json() -> None:
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(b"\xff\xfe")
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(b"{")
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(b'["not","an","object"]')


def test_decoder_rejects_duplicate_json_keys() -> None:
    data = (
        b'{"candidates":[],"candidates":[],"requested_k":1,"schema":"'
        + SCHEMA.encode("ascii")
        + b'","utterances":["a"]}'
    )
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(data)


def test_decoder_rejects_missing_extra_and_unknown_schema_keys() -> None:
    document = document_of(single_set())
    missing = copy.deepcopy(document)
    del missing["schema"]
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(missing))

    extra = copy.deepcopy(document)
    extra["extra"] = 1
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(extra))

    unknown = copy.deepcopy(document)
    unknown["schema"] = "v3-m3-candidates.2"
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(unknown))

    nested = copy.deepcopy(document)
    nested["candidates"][0]["graph"]["extra"] = 1
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(nested))


def test_decoder_rejects_wrong_wrapper_tags() -> None:
    document = document_of(single_set())
    swapped_id = copy.deepcopy(document)
    swapped_id["candidates"][0]["graph"]["local_variables"][0]["id"]["type"] = "SymbolId"
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(swapped_id))

    swapped_term = copy.deepcopy(document)
    swapped_term["candidates"][0]["graph"]["local_variables"][0]["type"] = "ConstantRef"
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(swapped_term))

    swapped_polarity = copy.deepcopy(document)
    swapped_polarity["candidates"][0]["graph"]["literals"][0]["polarity"] = "unknown"
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(swapped_polarity))

    swapped_kind = copy.deepcopy(document)
    swapped_kind["candidates"][0]["source_spans"][0]["element"]["kind"] = "sentence"
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(swapped_kind))

    swapped_query = copy.deepcopy(document)
    swapped_query["candidates"][0]["graph"]["query"]["kind"] = "truth"
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(swapped_query))

    swapped_diagnostic = copy.deepcopy(document)
    swapped_diagnostic["candidates"][0]["diagnostics"] = ["unknown_code"]
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(swapped_diagnostic))


def test_decoder_rejects_non_canonical_and_extreme_floats() -> None:
    document = document_of(single_set())
    for replacement in ("0.5", "-0x0.0p+0", "0x1p+99999", "0X1.0000000000000P-1", "nan", 0.0):
        broken = copy.deepcopy(document)
        broken["candidates"][0]["log_probability"] = replacement
        with pytest.raises(MeaningSerializationError):
            candidate_set_from_bytes(encode_document(broken))


def test_decoder_rejects_non_canonical_scalar_json_types() -> None:
    document = document_of(single_set())
    broken_k = copy.deepcopy(document)
    broken_k["requested_k"] = True
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(broken_k))

    broken_index = copy.deepcopy(document)
    broken_index["candidates"][0]["source_spans"][0]["element"]["index"] = "0"
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(broken_index))

    broken_utterance = copy.deepcopy(document)
    broken_utterance["utterances"] = [1]
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(broken_utterance))

    broken_required = copy.deepcopy(document)
    broken_required["candidates"][0]["graph"]["literals"][0]["atom"]["signature"]["roles"][0]["required"] = 1
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(broken_required))


def test_decoder_rejects_non_canonical_array_order() -> None:
    document = document_of(paired_set())
    reordered = copy.deepcopy(document)
    reordered["candidates"].reverse()
    with pytest.raises((MeaningSerializationError, CandidateSetError)):
        candidate_set_from_bytes(encode_document(reordered))

    bindings = copy.deepcopy(document)
    for item in bindings["candidates"]:
        item["graph"]["literals"][0]["atom"]["bindings"].reverse()
    with pytest.raises(MeaningSerializationError):
        candidate_set_from_bytes(encode_document(bindings))


def test_decoder_wraps_core_constructor_failures() -> None:
    document = document_of(single_set())
    broken = copy.deepcopy(document)
    broken["candidates"][0]["graph"]["local_variables"][0]["id"]["value"] = ""
    with pytest.raises(MeaningSerializationError) as error:
        candidate_set_from_bytes(encode_document(broken))
    assert error.value.__cause__ is not None


def test_decoder_preserves_specific_constructor_error_types() -> None:
    document = document_of(single_set())

    span_syntax = copy.deepcopy(document)
    span_syntax["candidates"][0]["source_spans"][0]["end"] = 0
    with pytest.raises(SourceSpanError):
        candidate_set_from_bytes(encode_document(span_syntax))

    out_of_range = copy.deepcopy(document)
    out_of_range["candidates"][0]["source_spans"][0]["end"] = 99
    with pytest.raises(CandidateSetError):
        candidate_set_from_bytes(encode_document(out_of_range))

    unresolved = copy.deepcopy(document)
    unresolved["candidates"][0]["unresolved_variables"] = [
        {"type": "VariableRef", "id": {"type": "VarId", "value": "v0"}, "sort": {"type": "SortId", "value": "s0"}}
    ]
    with pytest.raises(MeaningValidationError):
        candidate_set_from_bytes(encode_document(unresolved))

    bad_k = copy.deepcopy(document)
    bad_k["requested_k"] = 9
    with pytest.raises(CandidateSetError):
        candidate_set_from_bytes(encode_document(bad_k))


def test_graph_canonical_bytes_cover_graph_structure_only() -> None:
    graph = possession_graph()
    data = graph_canonical_bytes(graph)
    assert json.loads(data.decode("utf-8")).keys() == {
        "literals",
        "equalities",
        "local_variables",
        "query",
    }
    assert meaning_graph_sha256(graph) == meaning_graph_sha256(possession_graph())
    with pytest.raises(TypeError):
        graph_canonical_bytes(None)
