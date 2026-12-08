"""From an LLM-written meaning to an answer computed by the existing logic route.

The LLM never answers in the hybrid condition. Its JSON is validated, turned
into the structured world and query that R3-G already feeds to the R1 compiler
and exact inference, and the route (answer / clarify) is read from that result.
"""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256

from ..connection import ProgramBatch, ProgramCandidate, evaluate_program_batch
from ..r3g.route import (MAX_ASSIGNMENTS, MAX_COMPILE_CELLS, MAX_TOTAL_ASSIGNMENTS,
                         _meaning_program, enumerate_targets, validate_world_query)


class InvalidMeaning(ValueError):
    """The rewritten meaning cannot be a world and question of this task."""


def meaning_to_world(labels, names, meaning) -> tuple[dict, dict]:
    """Validate the LLM's JSON and build the structured world and query.

    Repeating a fact is not an error (the record may restate one); stating two
    different names for one individual is.
    """
    if type(meaning) is not dict or set(meaning) != {"names", "owns", "anchor", "hops", "focus"}:
        raise InvalidMeaning("meaning must have exactly names, owns, anchor, hops, focus")
    identifier = {label: f"e{index}" for index, label in enumerate(labels)}
    assigned = {}
    if type(meaning["names"]) is not list:
        raise InvalidMeaning("names must be a list")
    for item in meaning["names"]:
        if type(item) is not dict or set(item) != {"label", "name"}:
            raise InvalidMeaning("each name entry needs label and name")
        if item["label"] not in identifier or item["name"] not in names:
            raise InvalidMeaning("name entry uses a value outside the quoted inventory")
        if assigned.setdefault(item["label"], item["name"]) != item["name"]:
            raise InvalidMeaning("one individual was given two names")
    if set(assigned) != set(labels):
        raise InvalidMeaning("not every individual was given a name")
    edges = []
    if type(meaning["owns"]) is not list:
        raise InvalidMeaning("owns must be a list")
    for item in meaning["owns"]:
        if type(item) is not dict or set(item) != {"owner", "owned"}:
            raise InvalidMeaning("each ownership entry needs owner and owned")
        if item["owner"] not in identifier or item["owned"] not in identifier:
            raise InvalidMeaning("ownership entry uses a value outside the quoted inventory")
        edge = [identifier[item["owner"]], identifier[item["owned"]]]
        if edge not in edges:
            edges.append(edge)
    anchor, hops, focus = meaning["anchor"], meaning["hops"], meaning["focus"]
    if anchor not in identifier or (focus is not None and focus not in identifier):
        raise InvalidMeaning("anchor or focus is outside the quoted inventory")
    if type(hops) is not int:
        raise InvalidMeaning("hops must be an integer")
    world = {"entities": [{"id": identifier[label], "label": label, "name": assigned[label]}
                          for label in labels],
             "edges": edges, "name_domain": list(names)}
    query = {"anchor": identifier[anchor], "hops": hops,
             "focus": None if focus is None else identifier[focus]}
    try:
        validate_world_query(world, query)
    except ValueError as error:
        raise InvalidMeaning(str(error)) from error
    return world, query


def assemble(sentences) -> dict:
    """Join one-line meanings into the whole-question meaning. No fact is invented or dropped.

    The question must state its starting point and its number of steps exactly
    once each; a second, different statement of either makes the meaning invalid.
    """
    names, owns, single = [], [], {"anchor": [], "hops": [], "focus": []}
    for item in sentences:
        if type(item) is not dict or "type" not in item:
            raise InvalidMeaning("a line was not rewritten")
        kind = item["type"]
        if kind == "name":
            names.append({"label": item.get("label"), "name": item.get("name")})
        elif kind == "owns":
            owns.append({"owner": item.get("owner"), "owned": item.get("owned")})
        elif kind in ("anchor", "focus"):
            single[kind].append(item.get("label"))
        elif kind == "hops":
            single["hops"].append(item.get("hops"))
        elif kind != "other":
            raise InvalidMeaning("unknown line type")
    for kind, least in (("anchor", 1), ("hops", 1), ("focus", 0)):
        distinct = list(dict.fromkeys(single[kind]))
        if len(distinct) > 1 or len(distinct) < least or None in distinct:
            raise InvalidMeaning(f"question needs exactly one clear {kind}"
                                 if least else "question limits the individual in two ways")
    return {"names": names, "owns": owns, "anchor": single["anchor"][0], "hops": single["hops"][0],
            "focus": single["focus"][0] if single["focus"] else None}


def core_answer(world: dict, query: dict, row_id: str) -> dict:
    """Run the structured world and query through the R1 compiler and inference."""
    entity_ids, edges, _, _ = validate_world_query(world, query)
    try:
        targets = enumerate_targets(entity_ids, edges, query)
    except ValueError as error:
        raise InvalidMeaning(str(error)) from error
    candidates = tuple(
        ProgramCandidate(f"target-{sha256(target.encode('utf-8')).hexdigest()[:16]}",
                         _meaning_program(row_id, world, target), Fraction(1, len(targets)))
        for target, _ in targets)
    result = evaluate_program_batch(ProgramBatch(row_id, candidates, True),
                                    max_compile_cells=MAX_COMPILE_CELLS,
                                    max_assignments=MAX_ASSIGNMENTS,
                                    max_total_assignments=MAX_TOTAL_ASSIGNMENTS)
    mixture = result.mixture
    if mixture is None:
        return {"route": "INCOMPLETE", "answer": None, "reason": "compile limit"}
    route = mixture.route.value
    if route == "ANSWER":
        return {"route": "ANSWER", "answer": mixture.answer.value, "targets": len(targets)}
    if route == "CLARIFY":
        return {"route": "CLARIFY", "answer": None, "targets": len(targets)}
    return {"route": "INCOMPLETE", "answer": None, "reason": route}


__all__ = ["InvalidMeaning", "assemble", "core_answer", "meaning_to_world"]
