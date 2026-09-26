"""Exact-hop structured query enumeration and R1 name-answer connection."""

from fractions import Fraction
from hashlib import sha256

from ..connection import (
    AttributeSlot, FunctionSignature, MeaningProgram, ProgramBatch,
    ProgramCandidate, SlotQuery, SortDomain, SourceBundle,
    evaluate_program_batch,
)
from ..core import (
    ConstantRef, PredicateId, SourceId, SortId, SymbolId, TypedEquality,
    VarId, VariableRef,
)

MAX_COMPILE_CELLS = 10_000
MAX_ASSIGNMENTS = 1_000
MAX_TOTAL_ASSIGNMENTS = 10_000


def validate_world_query(world: object, query: object) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...], dict[str, str], tuple[str, ...]]:
    if type(world) is not dict or set(world) != {"entities", "edges", "name_domain"}:
        raise ValueError("world must contain exactly entities, edges, and name_domain")
    if type(query) is not dict or set(query) != {"anchor", "hops", "focus"}:
        raise ValueError("query must contain exactly anchor, hops, and focus")
    entities = world["entities"]
    if type(entities) is not list or len(entities) != 6:
        raise ValueError("world requires exactly six entities")
    ids, labels, names = [], [], {}
    for entity in entities:
        if type(entity) is not dict or set(entity) != {"id", "label", "name"}:
            raise ValueError("each entity requires exactly id, label, and name")
        if any(type(entity[field]) is not str or not entity[field] or entity[field] != entity[field].strip()
               for field in ("id", "label", "name")):
            raise ValueError("entity fields must be nonempty trimmed strings")
        ids.append(entity["id"])
        labels.append(entity["label"])
        names[entity["id"]] = entity["name"]
    if len(set(ids)) != 6 or len(set(labels)) != 6:
        raise ValueError("entity IDs and labels must each be unique")

    name_domain = world["name_domain"]
    if (type(name_domain) is not list or len(name_domain) != 2
            or any(type(value) is not str or not value or value != value.strip() for value in name_domain)
            or len(set(name_domain)) != 2):
        raise ValueError("name_domain must contain exactly two unique trimmed strings")
    if any(name not in name_domain for name in names.values()):
        raise ValueError("each entity must have exactly one name in the registered domain")

    edges_raw = world["edges"]
    if type(edges_raw) is not list or len(edges_raw) != 5:
        raise ValueError("world requires exactly five directed edges")
    edges = []
    for edge in edges_raw:
        if (type(edge) is not list or len(edge) != 2
                or any(type(value) is not str for value in edge)
                or edge[0] not in names or edge[1] not in names or edge[0] == edge[1]):
            raise ValueError("edge endpoints must be distinct registered entity IDs")
        edges.append((edge[0], edge[1]))
    if len(set(edges)) != 5:
        raise ValueError("world edges must be unique")
    if _has_cycle(tuple(ids), tuple(edges)):
        raise ValueError("world ownership edges must form a DAG")

    anchor, hops, focus = query["anchor"], query["hops"], query["focus"]
    if type(anchor) is not str or anchor not in names:
        raise ValueError("query anchor must be a registered entity ID")
    if type(hops) is not int or not 0 <= hops <= 3:
        raise ValueError("query hops must be an integer from zero to three")
    if focus is not None and (type(focus) is not str or focus not in names):
        raise ValueError("query focus must be null or a registered entity ID")
    return tuple(ids), tuple(edges), names, tuple(name_domain)


def _has_cycle(entity_ids: tuple[str, ...], edges: tuple[tuple[str, str], ...]) -> bool:
    outgoing = {entity: [] for entity in entity_ids}
    for source, target in edges:
        outgoing[source].append(target)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        if any(visit(child) for child in outgoing[node]):
            return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(visit(node) for node in entity_ids)


def enumerate_targets(
    entity_ids: tuple[str, ...], edges: tuple[tuple[str, str], ...], query: dict,
) -> tuple[tuple[str, tuple[tuple[str, ...], ...]], ...]:
    """Return distinct targets and exact-hop witness paths, without name/gold access."""
    if type(entity_ids) is not tuple or any(type(item) is not str for item in entity_ids):
        raise TypeError("entity_ids must be a tuple of strings")
    if type(edges) is not tuple or any(type(edge) is not tuple or len(edge) != 2 for edge in edges):
        raise TypeError("edges must be a tuple of pairs")
    if type(query) is not dict or set(query) != {"anchor", "hops", "focus"}:
        raise ValueError("invalid structured query")
    ids = set(entity_ids)
    if len(ids) != 6 or len(entity_ids) != 6:
        raise ValueError("exactly six unique entity IDs are required")
    if len(edges) != 5:
        raise ValueError("exactly five directed edges are required")
    for edge in edges:
        if (any(type(value) is not str for value in edge)
                or edge[0] not in ids or edge[1] not in ids or edge[0] == edge[1]):
            raise ValueError("edge endpoints must be distinct registered IDs")
    if len(set(edges)) != len(edges):
        raise ValueError("edges must be unique")
    if _has_cycle(entity_ids, edges):
        raise ValueError("ownership edges must form a DAG")
    anchor, hops, focus = query["anchor"], query["hops"], query["focus"]
    if type(anchor) is not str or anchor not in ids:
        raise ValueError("anchor is not registered")
    if type(hops) is not int or not 0 <= hops <= 3:
        raise ValueError("hops must be an integer from zero to three")
    if focus is not None and (type(focus) is not str or focus not in ids):
        raise ValueError("focus is not registered")

    outgoing = {entity: [] for entity in entity_ids}
    for owner, owned in edges:
        outgoing[owner].append(owned)
    paths: tuple[tuple[str, ...], ...] = ((anchor,),)
    for _ in range(hops):
        paths = tuple(path + (target,) for path in paths
                      for target in sorted(outgoing[path[-1]]))
    witnesses: dict[str, list[tuple[str, ...]]] = {}
    for path in paths:
        witnesses.setdefault(path[-1], []).append(path)
    if focus is not None:
        witnesses = {focus: witnesses[focus]} if focus in witnesses else {}
    if not witnesses:
        raise ValueError("query has no permitted reachable entity")
    return tuple((target, tuple(sorted(set(witnesses[target])))) for target in sorted(witnesses))


def _meaning_program(row_id: str, world: dict, target: str) -> MeaningProgram:
    entity_sort, name_sort = SortId("r3g.entity"), SortId("r3g.name")
    entities = tuple(world["entities"])
    entity_values = tuple(SymbolId(item["id"]) for item in entities)
    name_values = tuple(SymbolId(value) for value in world["name_domain"])
    domains = (SortDomain(entity_sort, entity_values), SortDomain(name_sort, name_values))
    function = FunctionSignature(PredicateId("r3g.name-of"), entity_sort, name_sort)
    slots = tuple(AttributeSlot(VarId("r3g.slot." + item["id"]), function,
                                ConstantRef(SymbolId(item["id"]), entity_sort)) for item in entities)
    slot_by_entity = {slot.entity.id.value: slot for slot in slots}
    sources = []
    for item in entities:
        slot = slot_by_entity[item["id"]]
        statement = TypedEquality(VariableRef(slot.id, name_sort), ConstantRef(SymbolId(item["name"]), name_sort))
        source_digest = sha256((row_id + "\0" + item["id"]).encode("utf-8")).hexdigest()
        sources.append(SourceBundle(SourceId("r3g.name." + source_digest), (statement,)))
    if target not in slot_by_entity:
        raise ValueError("target is not registered")
    return MeaningProgram(domains, slots, tuple(sources), SlotQuery(slot_by_entity[target].id))


def evaluate_record(record: dict) -> dict:
    if type(record) is not dict or set(record) != {"row_id", "split", "world", "query"}:
        raise ValueError("runtime record has an invalid field set")
    if type(record["row_id"]) is not str or not record["row_id"].strip():
        raise ValueError("row_id must be a nonempty string")
    if type(record["split"]) is not str or record["split"] not in ("train", "dev_tune"):
        raise ValueError("R3-G may only process train/dev_tune")
    entity_ids, edges, names, _ = validate_world_query(record["world"], record["query"])
    targets = enumerate_targets(entity_ids, edges, record["query"])
    candidates = tuple(
        ProgramCandidate(f"target-{sha256(target.encode('utf-8')).hexdigest()[:16]}",
                         _meaning_program(record["row_id"], record["world"], target),
                         Fraction(1, len(targets)))
        for target, _ in targets
    )
    batch = ProgramBatch(record["row_id"], candidates, True)
    result = evaluate_program_batch(batch, max_compile_cells=MAX_COMPILE_CELLS,
                                    max_assignments=MAX_ASSIGNMENTS,
                                    max_total_assignments=MAX_TOTAL_ASSIGNMENTS)
    mixture = result.mixture
    return {
        "row_id": record["row_id"], "split": record["split"],
        "targets": [{"entity_id": target, "witness_paths": [list(path) for path in witnesses]}
                    for target, witnesses in targets],
        "candidate_count": len(targets),
        "candidate_names": [[target, names[target]] for target, _ in targets],
        "status": result.status.value,
        "required_cells": result.required_cells,
        "unresolved_mass": [result.unresolved_mass.numerator, result.unresolved_mass.denominator],
        "domain": [] if mixture is None else [value.value for value in mixture.domain],
        "masses": [] if mixture is None else list(mixture.masses),
        "route": "COMPILE_LIMIT" if mixture is None else mixture.route.value,
        "answer": None if mixture is None or mixture.answer is None else mixture.answer.value,
        "candidates": [] if mixture is None else [
            {"candidate_id": item.candidate_id, "weight": [item.weight.numerator, item.weight.denominator],
             "status": item.status.value, "support": [value.value for value in item.support],
             "required_assignments": item.required_assignments, "reason": item.reason,
             "trace": _trace_json(item.inference.trace) if item.inference is not None else None}
            for item in mixture.candidates
        ],
    }


def _trace_json(value):
    from dataclasses import fields, is_dataclass
    from enum import Enum
    import math

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if is_dataclass(value):
        return {item.name: _trace_json(getattr(value, item.name)) for item in fields(value)}
    if type(value) is dict:
        return {str(key): _trace_json(item) for key, item in value.items()}
    if type(value) in (tuple, list):
        return [_trace_json(item) for item in value]
    if type(value) is float and not math.isfinite(value):
        return "-Infinity" if value < 0 else "Infinity"
    return value
