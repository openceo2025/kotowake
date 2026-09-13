"""Independent raw-world answer reference for the R2 ownership experiment.

Only declared IDs and directed edges determine reference candidates. Labels are
validated as surface data, never interpreted. Uniform mass is assigned to the
distinct reachable entities and then collected by name; this is an experimental
prior, not a probability inferred from Japanese wording.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class WorldAnswer:
    refs: tuple[str, ...]
    names: tuple[str, ...]
    probabilities: tuple[Fraction, ...]
    needs_clarification: bool


def _text(value: object, location: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{location} must be a string")
    if not value:
        raise ValueError(f"{location} must not be empty")
    return value


def _required(mapping: dict, key: str, location: str):
    if key not in mapping:
        raise ValueError(f"{location}.{key} is required")
    return mapping[key]


def evaluate_world(world: dict, query: dict) -> WorldAnswer:
    """Evaluate an exact-hop directed query, without generators or IR code.

World size, acyclicity, and the number of distinct names are deliberately not
restricted here. The generator owns those experimental restrictions. Repeated
edges or different paths to one entity never add votes. A focus must already
belong to the reachable set; it cannot override the query's ownership path.
"""
    if type(world) is not dict or type(query) is not dict:
        raise TypeError("world and query must be dictionaries")
    entities = _required(world, "entities", "world")
    edges = _required(world, "edges", "world")
    if type(entities) is not list or type(edges) is not list:
        raise TypeError("world.entities and world.edges must be lists")

    names_by_id: dict[str, str] = {}
    for index, entity in enumerate(entities):
        location = f"world.entities[{index}]"
        if type(entity) is not dict:
            raise TypeError(f"{location} must be a dictionary")
        identifier = _text(_required(entity, "id", location), f"{location}.id")
        _text(_required(entity, "label", location), f"{location}.label")
        name = _text(_required(entity, "name", location), f"{location}.name")
        if identifier in names_by_id:
            raise ValueError("entity IDs must be unique")
        names_by_id[identifier] = name

    outgoing: dict[str, set[str]] = {identifier: set() for identifier in names_by_id}
    for index, edge in enumerate(edges):
        if type(edge) is not list or len(edge) != 2:
            raise ValueError(f"world.edges[{index}] must be a two-element list")
        owner = _text(edge[0], f"world.edges[{index}][0]")
        owned = _text(edge[1], f"world.edges[{index}][1]")
        if owner not in names_by_id or owned not in names_by_id:
            raise ValueError("every edge endpoint must be a registered entity ID")
        outgoing[owner].add(owned)

    anchor = _text(_required(query, "anchor", "query"), "query.anchor")
    hops = _required(query, "hops", "query")
    if type(hops) is not int:
        raise TypeError("query.hops must be an integer, not bool")
    if not 0 <= hops <= 3:
        raise ValueError("query.hops must be between zero and three")
    if anchor not in names_by_id:
        raise ValueError("query.anchor must be a registered entity ID")
    focus = query.get("focus")
    if focus is not None:
        focus = _text(focus, "query.focus")
        if focus not in names_by_id:
            raise ValueError("query.focus must be a registered entity ID")

    reached = {anchor}
    for _ in range(hops):
        reached = {destination for origin in reached for destination in outgoing[origin]}
    if focus is not None:
        reached.intersection_update((focus,))
    if not reached:
        raise ValueError("query has no permitted reachable entity")

    refs = tuple(sorted(reached))
    counts = Counter(names_by_id[identifier] for identifier in refs)
    names = tuple(sorted(counts))
    probabilities = tuple(Fraction(counts[name], len(refs)) for name in names)
    return WorldAnswer(refs, names, probabilities, len(names) > 1)


__all__ = ["WorldAnswer", "evaluate_world"]
