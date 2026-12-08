"""World sources for R3-J that never touch a sealed evaluation file.

``holdout_structures`` are the eligible isomorphism classes that the R2
generator enumerated but did not place in train, dev_tune or dev_eval. They
give an independent unseen-family test without opening ``dev_eval``.

``recipe_rows`` repeats the twelve R2 variants for one structure (a test pins
it to the generator's own training rows). ``random_query_rows`` draws worlds
and queries the R2 recipe never forms: any anchor, every reachable depth, a
focus at any depth, shuffled facts. On the training families it is a
train-closed augmentation; on the held-out families it is a harder test.

Gold always comes from the independent ``world_reference`` calculator.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import random

from ..research_data.audit import gold, validate_world
from ..research_data.generate import (
    SCHEMA, SEED, _reach, digest, fingerprint, graph_key, render, structures,
)


LABEL_POOL = "カキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモラリルレロ"
HOLDOUT_NAMES = ("ソラ", "リク")
R2_FAMILIES = 64


def _eligible() -> dict:
    """Same eligibility rule and representative choice as ``generate.structures``."""
    representatives = {}
    for edges in combinations(tuple(combinations(range(6), 2)), 5):
        if not any(len(_reach(edges, v, 1)) >= 2 for v in range(6)):
            continue
        if not any(_reach(edges, v, h) for h in (2, 3) for v in range(6)):
            continue
        representatives.setdefault(graph_key(edges), edges)
    return representatives


def holdout_structures() -> tuple:
    """Eligible structures after the 64 that R2 used, in the generator's order."""
    representatives = _eligible()
    ordered = sorted(representatives, key=lambda key: digest((SEED, key)))
    used = structures()
    if tuple(representatives[key] for key in ordered[:R2_FAMILIES]) != used:
        raise RuntimeError("R2 structure enumeration changed; held-out families are undefined")
    return tuple(representatives[key] for key in ordered[R2_FAMILIES:])


def r2_structure_keys() -> frozenset:
    """Family fingerprints of every R2 split, derived from generator code only."""
    return frozenset(digest(graph_key(edges)) for edges in structures())


def _row(family, kind, split, world, query, options, generator):
    validate_world(world)
    return {"schema": SCHEMA, "row_id": f"{family}.{kind}", "root_id": family, "family_id": family,
            "split": split, "variant": kind, "world": world, "query": query,
            "render_options": options, "text": render(world, query, **options),
            "gold": gold(world, query), "generator": generator}


def recipe_rows(raw_edges, index: int, names, split: str) -> list[dict]:
    """The twelve R2 variants for one structure, as ``generate.draft_rows`` forms them."""
    names = list(names)
    rng = random.Random(SEED + index)
    labels = list(LABEL_POOL)
    rng.shuffle(labels)
    world = {"entities": [{"id": f"e{i}", "label": labels[i], "name": names[i % 2]}
                          for i in range(6)],
             "edges": [[f"e{a}", f"e{b}"] for a, b in raw_edges], "name_domain": names}
    fork = next(v for v in range(6) if len(_reach(raw_edges, v, 1)) >= 2)
    targets = sorted(_reach(raw_edges, fork, 1))
    for target in targets:
        world["entities"][target]["name"] = names[0] if target == targets[0] else names[1]
    base = {"anchor": f"e{fork}", "hops": 1, "focus": None}
    variants = []

    def add(kind, variant_world, query, **options):
        variants.append((kind, deepcopy(variant_world), dict(query), options))

    add("context_a", world, dict(base, focus=f"e{targets[0]}"))
    add("context_b", world, dict(base, focus=f"e{targets[1]}"))
    same = deepcopy(world)
    for target in targets:
        same["entities"][target]["name"] = names[0]
    add("ambiguous_same_answer", same, base)
    add("ambiguous_different_answers", world, base)
    changed = deepcopy(world)
    changed["entities"][targets[0]]["name"] = names[1]
    add("name_intervention", changed, dict(base, focus=f"e{targets[0]}"))
    hops, anchor = max((h, v) for h in (2, 3) for v in range(6) if _reach(raw_edges, v, h))
    add("depth", world, {"anchor": f"e{anchor}", "hops": hops, "focus": None})
    add("direct", world, {"anchor": f"e{targets[0]}", "hops": 0, "focus": None})
    add("fact_order", world, base, reverse=True)
    add("source_replay", world, base, replay=True)
    renamed = deepcopy(world)
    for entity in renamed["entities"]:
        entity["label"] = "別" + entity["label"]
    add("renamed", renamed, base)
    other = next(v for v in range(6) if v != fork and _reach(raw_edges, v, 1))
    add("anchor_intervention", world, {"anchor": f"e{other}", "hops": 1, "focus": None})
    nuisance = deepcopy(world)
    flipped = nuisance["entities"][fork]
    flipped["name"] = names[1] if flipped["name"] == names[0] else names[0]
    add("irrelevant_name", nuisance, base)
    family = fingerprint(world)
    return [_row(family, kind, split, variant_world, query, options, "r3j:r2-recipe")
            for kind, variant_world, query, options in variants]


def random_query_rows(structure_list, names, per_structure: int, seed: int, split: str) -> list[dict]:
    """Random relabelling, naming, fact order and query over the given structures.

    Depth is drawn uniformly over the depths that some anchor can reach, so the
    four depths are close to balanced instead of 10:1:1 as in the R2 recipe.
    """
    rng = random.Random(seed)
    names = list(names)
    rows = []
    for raw_edges in structure_list:
        for number in range(per_structure):
            vertex_to_entity = rng.sample(range(6), 6)
            labels = rng.sample(LABEL_POOL, 6)
            if rng.random() < .25:
                labels = ["別" + label for label in labels]
            entities = [{"id": f"e{i}", "label": labels[i], "name": rng.choice(names)}
                        for i in range(6)]
            rng.shuffle(entities)
            edges = [[f"e{vertex_to_entity[a]}", f"e{vertex_to_entity[b]}"] for a, b in raw_edges]
            rng.shuffle(edges)
            domain = names if rng.random() < .5 else names[::-1]
            world = {"entities": entities, "edges": edges, "name_domain": list(domain)}
            pairs = {tuple(edge) for edge in edges}
            reachable = []
            for anchor in range(6):
                frontier = {f"e{anchor}"}
                for hops in range(4):
                    if hops:
                        frontier = {b for a, b in pairs if a in frontier}
                    if frontier:
                        reachable.append((f"e{anchor}", hops, sorted(frontier)))
            hops = rng.choice(sorted({option[1] for option in reachable}))
            anchor, hops, frontier = rng.choice([o for o in reachable if o[1] == hops])
            focus = rng.choice(frontier) if rng.random() < .4 else None
            query = {"anchor": anchor, "hops": hops, "focus": focus}
            options = {"reverse": rng.random() < .5, "replay": rng.random() < .15}
            family = fingerprint(world)
            rows.append(_row(family, f"random_{number:03d}", split, world, query, options,
                             "r3j:random-query"))
    return rows


def train_structures(train_rows: list[dict]) -> list[tuple]:
    """One edge structure per training family, read from the training rows only."""
    by_family = {}
    for row in train_rows:
        edges = tuple(sorted((int(a[1:]), int(b[1:])) for a, b in row["world"]["edges"]))
        if by_family.setdefault(row["family_id"], edges) != edges:
            raise ValueError("a training family must have one edge structure")
    return [by_family[family] for family in sorted(by_family)]


__all__ = ["HOLDOUT_NAMES", "holdout_structures", "r2_structure_keys", "random_query_rows",
           "recipe_rows", "train_structures"]
