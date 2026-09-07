"""Canonical JSON encoding and fail-closed decoding for M3-B candidate sets.

The encoder emits exactly one byte string per value: UTF-8, sorted keys, tight
separators, ASCII-escaped text, canonical ``float.hex`` scalars, no byte order
mark, and no trailing newline. The decoder accepts only that canonical form and
returns the identical value, or raises.
"""

from __future__ import annotations

import json
import math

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

from kotowake.v3.semantics.types import (
    DiagnosticCode,
    FillerIntent,
    MeaningCandidate,
    MeaningCandidateSet,
    MeaningElementKind,
    MeaningElementRef,
    MeaningGraph,
    MeaningSerializationError,
    SourceSpan,
    TruthIntent,
)
from kotowake.v3.semantics.validation import id_key

SCHEMA = "v3-m3-candidates.1"

_ROOT_KEYS = frozenset({"schema", "utterances", "requested_k", "candidates"})
_CANDIDATE_KEYS = frozenset(
    {"graph", "log_probability", "source_spans", "unresolved_variables", "diagnostics"}
)
_GRAPH_KEYS = frozenset({"literals", "equalities", "local_variables", "query"})
_SPAN_KEYS = frozenset({"element", "utterance_index", "start", "end"})
_ELEMENT_KEYS = frozenset({"kind", "index"})
_ID_KEYS = frozenset({"type", "value"})
_TERM_KEYS = frozenset({"type", "id", "sort"})
_ROLE_SPEC_KEYS = frozenset({"id", "sort", "required"})
_SIGNATURE_KEYS = frozenset({"id", "roles"})
_BINDING_KEYS = frozenset({"role", "term"})
_ATOM_KEYS = frozenset({"signature", "bindings"})
_LITERAL_KEYS = frozenset({"atom", "polarity"})
_EQUALITY_KEYS = frozenset({"left", "right"})
_TRUTH_QUERY_KEYS = frozenset({"kind", "literal"})
_FILLER_QUERY_KEYS = frozenset({"kind", "literal", "target"})


def _encode(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _id_document(value: object) -> dict[str, object]:
    wrapper, text = id_key(value)
    return {"type": wrapper, "value": text}


def _term_document(term: object) -> dict[str, object]:
    if isinstance(term, ConstantRef):
        return {"type": "ConstantRef", "id": _id_document(term.id), "sort": _id_document(term.sort)}
    if isinstance(term, VariableRef):
        return {"type": "VariableRef", "id": _id_document(term.id), "sort": _id_document(term.sort)}
    raise TypeError("term must be ConstantRef or VariableRef")


def _role_spec_document(value: RoleSpec) -> dict[str, object]:
    return {"id": _id_document(value.id), "sort": _id_document(value.sort), "required": value.required}


def _signature_document(value: PredicateSignature) -> dict[str, object]:
    return {
        "id": _id_document(value.id),
        "roles": [_role_spec_document(role) for role in value.roles],
    }


def _binding_document(value: Binding) -> dict[str, object]:
    return {"role": _id_document(value.role), "term": _term_document(value.term)}


def _atom_document(value: Atom) -> dict[str, object]:
    return {
        "signature": _signature_document(value.signature),
        "bindings": [_binding_document(binding) for binding in value.bindings],
    }


def _literal_document(value: Literal) -> dict[str, object]:
    return {"atom": _atom_document(value.atom), "polarity": value.polarity.value}


def _equality_document(value: TypedEquality) -> dict[str, object]:
    return {"left": _term_document(value.left), "right": _term_document(value.right)}


def _query_document(value: object) -> dict[str, object]:
    if isinstance(value, TruthIntent):
        return {"kind": "truth", "literal": _literal_document(value.literal)}
    if isinstance(value, FillerIntent):
        return {
            "kind": "filler",
            "literal": _literal_document(value.literal),
            "target": _term_document(value.target),
        }
    raise TypeError("query must be TruthIntent or FillerIntent")


def _graph_document(value: MeaningGraph) -> dict[str, object]:
    return {
        "literals": [_literal_document(item) for item in value.literals],
        "equalities": [_equality_document(item) for item in value.equalities],
        "local_variables": [_term_document(item) for item in value.local_variables],
        "query": None if value.query is None else _query_document(value.query),
    }


def _span_document(value: SourceSpan) -> dict[str, object]:
    return {
        "element": {"kind": value.element.kind.value, "index": value.element.index},
        "utterance_index": value.utterance_index,
        "start": value.start,
        "end": value.end,
    }


def _candidate_document(value: MeaningCandidate) -> dict[str, object]:
    return {
        "graph": _graph_document(value.graph),
        "log_probability": value.log_probability.hex(),
        "source_spans": [_span_document(item) for item in value.source_spans],
        "unresolved_variables": [_term_document(item) for item in value.unresolved_variables],
        "diagnostics": [item.value for item in value.diagnostics],
    }


def graph_canonical_bytes(graph: MeaningGraph) -> bytes:
    """The canonical graph JSON used for graph identity and tie ordering."""
    if not isinstance(graph, MeaningGraph):
        raise TypeError("graph must be MeaningGraph")
    return _encode(_graph_document(graph))


def candidate_set_to_bytes(value: MeaningCandidateSet) -> bytes:
    """The single canonical byte string of one validated candidate set."""
    if not isinstance(value, MeaningCandidateSet):
        raise TypeError("value must be MeaningCandidateSet")
    document = {
        "schema": SCHEMA,
        "utterances": list(value.utterances),
        "requested_k": value.requested_k,
        "candidates": [_candidate_document(item) for item in value.candidates],
    }
    return _encode(document)


def _object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, item in pairs:
        if key in result:
            raise MeaningSerializationError(f"duplicate JSON key: {key}")
        result[key] = item
    return result


def _require_object(value: object, keys: frozenset[str], label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise MeaningSerializationError(f"{label} must be a JSON object")
    if frozenset(value) != keys:
        raise MeaningSerializationError(f"{label} has missing or extra keys")
    return value


def _require_array(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise MeaningSerializationError(f"{label} must be a JSON array")
    return value


def _require_text(value: object, label: str) -> str:
    if type(value) is not str:
        raise MeaningSerializationError(f"{label} must be a JSON string")
    return value


def _require_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise MeaningSerializationError(f"{label} must be a JSON integer")
    return value


def _require_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise MeaningSerializationError(f"{label} must be a JSON boolean")
    return value


def _build(factory: object, *arguments: object) -> object:
    try:
        return factory(*arguments)
    except (TypeError, ValueError) as error:
        raise MeaningSerializationError("encoded document holds an invalid core value") from error


def _decode_enum(enum_type: object, value: object, label: str) -> object:
    text = _require_text(value, label)
    try:
        return enum_type(text)
    except ValueError as error:
        raise MeaningSerializationError(f"{label} has an unknown value") from error


def _decode_hex_float(value: object, label: str) -> float:
    text = _require_text(value, label)
    try:
        result = float.fromhex(text)
    except (OverflowError, ValueError) as error:
        raise MeaningSerializationError(f"{label} must be a hexadecimal float string") from error
    if not math.isfinite(result):
        raise MeaningSerializationError(f"{label} must be finite")
    if result == 0.0 and math.copysign(1.0, result) < 0.0:
        raise MeaningSerializationError(f"{label} must not be negative zero")
    if result.hex() != text:
        raise MeaningSerializationError(f"{label} must use canonical float.hex form")
    return result


def _decode_id(document: object, expected: object, label: str) -> object:
    item = _require_object(document, _ID_KEYS, label)
    if _require_text(item["type"], f"{label} type") != expected.__name__:
        raise MeaningSerializationError(f"{label} has a foreign wrapper tag")
    return _build(expected, _require_text(item["value"], f"{label} value"))


def _decode_term(document: object, label: str) -> object:
    item = _require_object(document, _TERM_KEYS, label)
    tag = _require_text(item["type"], f"{label} type")
    sort = _decode_id(item["sort"], SortId, f"{label} sort")
    if tag == "ConstantRef":
        return _build(ConstantRef, _decode_id(item["id"], SymbolId, f"{label} id"), sort)
    if tag == "VariableRef":
        return _build(VariableRef, _decode_id(item["id"], VarId, f"{label} id"), sort)
    raise MeaningSerializationError(f"{label} has a foreign term tag")


def _decode_variable(document: object, label: str) -> VariableRef:
    term = _decode_term(document, label)
    if not isinstance(term, VariableRef):
        raise MeaningSerializationError(f"{label} must be a variable term")
    return term


def _decode_role_spec(document: object, label: str) -> object:
    item = _require_object(document, _ROLE_SPEC_KEYS, label)
    return _build(
        RoleSpec,
        _decode_id(item["id"], RoleId, f"{label} id"),
        _decode_id(item["sort"], SortId, f"{label} sort"),
        _require_bool(item["required"], f"{label} required"),
    )


def _decode_signature(document: object, label: str) -> object:
    item = _require_object(document, _SIGNATURE_KEYS, label)
    roles = tuple(
        _decode_role_spec(entry, f"{label} role") for entry in _require_array(item["roles"], f"{label} roles")
    )
    return _build(PredicateSignature, _decode_id(item["id"], PredicateId, f"{label} id"), roles)


def _decode_binding(document: object, label: str) -> object:
    item = _require_object(document, _BINDING_KEYS, label)
    return _build(
        Binding,
        _decode_id(item["role"], RoleId, f"{label} role"),
        _decode_term(item["term"], f"{label} term"),
    )


def _decode_atom(document: object, label: str) -> object:
    item = _require_object(document, _ATOM_KEYS, label)
    signature = _decode_signature(item["signature"], f"{label} signature")
    bindings = tuple(
        _decode_binding(entry, f"{label} binding")
        for entry in _require_array(item["bindings"], f"{label} bindings")
    )
    return _build(Atom, signature, bindings)


def _decode_literal(document: object, label: str) -> object:
    item = _require_object(document, _LITERAL_KEYS, label)
    atom = _decode_atom(item["atom"], f"{label} atom")
    polarity = _decode_enum(Polarity, item["polarity"], f"{label} polarity")
    return _build(Literal, atom, polarity)


def _decode_equality(document: object, label: str) -> object:
    item = _require_object(document, _EQUALITY_KEYS, label)
    return _build(
        TypedEquality,
        _decode_term(item["left"], f"{label} left"),
        _decode_term(item["right"], f"{label} right"),
    )


def _decode_query(document: object) -> object:
    if not isinstance(document, dict):
        raise MeaningSerializationError("query must be a JSON object")
    kind = document.get("kind")
    if kind == "truth":
        item = _require_object(document, _TRUTH_QUERY_KEYS, "truth query")
        return TruthIntent(_decode_literal(item["literal"], "query literal"))
    if kind == "filler":
        item = _require_object(document, _FILLER_QUERY_KEYS, "filler query")
        return FillerIntent(
            _decode_literal(item["literal"], "query literal"),
            _decode_variable(item["target"], "query target"),
        )
    raise MeaningSerializationError("query has a foreign kind tag")


def _decode_graph(document: object) -> MeaningGraph:
    item = _require_object(document, _GRAPH_KEYS, "meaning graph")
    literals = tuple(
        _decode_literal(entry, "literal") for entry in _require_array(item["literals"], "literals")
    )
    equalities = tuple(
        _decode_equality(entry, "equality") for entry in _require_array(item["equalities"], "equalities")
    )
    local_variables = tuple(
        _decode_variable(entry, "local variable")
        for entry in _require_array(item["local_variables"], "local variables")
    )
    query = None if item["query"] is None else _decode_query(item["query"])
    return MeaningGraph(literals, equalities, local_variables, query)


def _decode_span(document: object) -> SourceSpan:
    item = _require_object(document, _SPAN_KEYS, "source span")
    element_document = _require_object(item["element"], _ELEMENT_KEYS, "span element")
    kind = _decode_enum(MeaningElementKind, element_document["kind"], "span element kind")
    element = MeaningElementRef(kind, _require_int(element_document["index"], "span element index"))
    return SourceSpan(
        element,
        _require_int(item["utterance_index"], "span utterance index"),
        _require_int(item["start"], "span start"),
        _require_int(item["end"], "span end"),
    )


def _decode_candidate(document: object) -> MeaningCandidate:
    item = _require_object(document, _CANDIDATE_KEYS, "candidate")
    graph = _decode_graph(item["graph"])
    log_probability = _decode_hex_float(item["log_probability"], "candidate log probability")
    spans = tuple(
        _decode_span(entry) for entry in _require_array(item["source_spans"], "candidate source spans")
    )
    unresolved = tuple(
        _decode_variable(entry, "unresolved variable")
        for entry in _require_array(item["unresolved_variables"], "candidate unresolved variables")
    )
    diagnostics = tuple(
        _decode_enum(DiagnosticCode, entry, "candidate diagnostic")
        for entry in _require_array(item["diagnostics"], "candidate diagnostics")
    )
    return MeaningCandidate(graph, log_probability, spans, unresolved, diagnostics)


def _load_document(data: bytes) -> object:
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_object_without_duplicate_keys)
    except MeaningSerializationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MeaningSerializationError("encoded candidate set is not valid UTF-8 JSON") from error


def candidate_set_from_bytes(data: bytes) -> MeaningCandidateSet:
    """Decode exactly the canonical byte string produced by the encoder."""
    if not isinstance(data, bytes):
        raise TypeError("encoded candidate set must be bytes")
    if data[:3] == b"\xef\xbb\xbf":
        raise MeaningSerializationError("encoded candidate set must not carry a byte order mark")
    if data.strip() != data:
        raise MeaningSerializationError("encoded candidate set must not be padded with whitespace")
    root = _require_object(_load_document(data), _ROOT_KEYS, "candidate set")
    if _require_text(root["schema"], "schema") != SCHEMA:
        raise MeaningSerializationError("unknown candidate set schema")
    utterances = tuple(
        _require_text(entry, "utterance") for entry in _require_array(root["utterances"], "utterances")
    )
    requested_k = _require_int(root["requested_k"], "requested k")
    candidates = tuple(
        _decode_candidate(entry) for entry in _require_array(root["candidates"], "candidates")
    )
    value = MeaningCandidateSet(utterances, requested_k, candidates)
    if candidate_set_to_bytes(value) != data:
        raise MeaningSerializationError("encoded candidate set is not in canonical form")
    return value
