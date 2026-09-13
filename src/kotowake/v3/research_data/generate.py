"""Fresh finite worlds and intervention families, without legacy corpus input."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
import random

SEED = 20260912
SCHEMA = "r2-contrast.1"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return sha256(encoded(value)).hexdigest()


@lru_cache(maxsize=4096)
def graph_key(edges, size=6):
    """Canonical directed graph, invariant under every vertex bijection.

    Degree classes restrict permutations safely: an isomorphism preserves
    ordered in/out degrees. Names, query, sources and root IDs are excluded.
    """
    groups = {}
    for v in range(size):
        degree = (sum(b == v for a, b in edges), sum(a == v for a, b in edges))
        groups.setdefault(degree, []).append(v)
    groups = [groups[k] for k in sorted(groups)]
    keys = []
    for choices in product(*(permutations(g) for g in groups)):
        order = tuple(v for group in choices for v in group)
        remap = {v: i for i, v in enumerate(order)}
        keys.append(tuple(sorted((remap[a], remap[b]) for a, b in edges)))
    return size, min(keys)


def fingerprint(world):
    ids = {e["id"]: i for i, e in enumerate(world["entities"])}
    edges = tuple(sorted((ids[a], ids[b]) for a, b in world["edges"]))
    return digest(graph_key(edges, len(ids)))


def _reach(edges, anchor, hops):
    current = {anchor}
    for _ in range(hops):
        current = {b for a, b in edges if a in current}
    return current


@lru_cache(maxsize=1)
def structures():
    representatives = {}
    possible = tuple(combinations(range(6), 2))  # increasing edges imply DAG
    for edges in combinations(possible, 5):
        forks = [v for v in range(6) if len(_reach(edges, v, 1)) >= 2]
        deep = [(h, v) for h in (2, 3) for v in range(6) if _reach(edges, v, h)]
        if not forks or not deep:
            continue
        key = graph_key(edges)
        representatives.setdefault(key, edges)
    ordered = sorted(representatives, key=lambda k: digest((SEED, k)))
    if len(ordered) < 64:
        raise ValueError(f"only {len(ordered)} eligible structural families, need 64")
    return tuple(representatives[k] for k in ordered[:64])


def render(world, query, *, reverse=False, replay=False):
    labels = {e["id"]: e["label"] for e in world["entities"]}
    def mention(e):
        return f"識別呼称『{labels[e]}』の個体"
    facts = [(f"name.{e['id']}", f"{mention(e['id'])}の名前は『{e['name']}』です。") for e in world["entities"]]
    facts += [(f"owns.{a}.{b}", f"{mention(a)}が、{mention(b)}を所有しています。") for a, b in world["edges"]]
    # Source IDs identify repeated utterances, not hidden roles/entity indices.
    facts = [("s" + sha256(text.encode("utf-8")).hexdigest()[:12], text) for _, text in facts]
    if reverse:
        facts.reverse()
    if replay:
        facts.append(facts[0])  # same source, explicitly marked below
    names = "、".join(f"『{v}』" for v in world["name_domain"])
    header = f"これは架空の個体についての完全な記録です。名前の値は{names}の二つです。所有関係は以下に挙げるものだけです。"
    lines = [header] + [f"[出典:{sid}] {text}" for sid, text in facts]
    lines += [f"起点は{mention(query['anchor'])}です。",
              f"起点から所有関係を所有者から所有対象の向きにちょうど{query['hops']}回たどって到達する個体のうち、一つを指しています。0回の場合は起点そのものです。"]
    if query["focus"] is not None:
        lines.append(f"ここで指す個体は{mention(query['focus'])}に限定します。")
    lines.append("指している個体の名前は何ですか。記録だけでは名前が一つに定まらない場合は確認が必要です。")
    return "\n".join(lines)


def draft_rows():
    """Rows stay quarantined until independent review and seal; no inline gold."""
    rows = []
    for index, raw_edges in enumerate(structures()):
        split = "train" if index < 40 else "dev_tune" if index < 48 else "dev_eval"
        rng = random.Random(SEED + index)
        labels = list("カキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモラリルレロ")
        rng.shuffle(labels)
        names = ["ハル", "アキ"] if split == "train" else ["ユイ", "ノア"] if split == "dev_tune" else ["ミオ", "レン"]
        world = {"entities": [{"id": f"e{i}", "label": labels[i], "name": names[i % 2]} for i in range(6)],
                 "edges": [[f"e{a}", f"e{b}"] for a, b in raw_edges], "name_domain": names}
        fork = next(v for v in range(6) if len(_reach(raw_edges, v, 1)) >= 2)
        targets = sorted(_reach(raw_edges, fork, 1))
        for t in targets:
            world["entities"][t]["name"] = names[0] if t == targets[0] else names[1]
        base = {"anchor": f"e{fork}", "hops": 1, "focus": None}
        family = fingerprint(world)
        variants = []
        def add(kind, w, q, **options):
            variants.append((kind, deepcopy(w), dict(q), options))
        add("context_a", world, dict(base, focus=f"e{targets[0]}"))
        add("context_b", world, dict(base, focus=f"e{targets[1]}"))
        same = deepcopy(world)
        for t in targets: same["entities"][t]["name"] = names[0]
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
        # A label bijection, not extra independent families or labels as names.
        for e in renamed["entities"]: e["label"] = "別" + e["label"]
        add("renamed", renamed, base)
        other = next(v for v in range(6) if v != fork and _reach(raw_edges, v, 1))
        add("anchor_intervention", world, {"anchor": f"e{other}", "hops": 1, "focus": None})
        nuisance = deepcopy(world)
        nuisance["entities"][fork]["name"] = names[1] if nuisance["entities"][fork]["name"] == names[0] else names[0]
        add("irrelevant_name", nuisance, base)
        for kind, w, q, options in variants:
            row = {"schema": SCHEMA, "row_id": f"{family}.{kind}", "root_id": family,
                   "family_id": family, "split": split, "variant": kind,
                   "world": w, "query": q, "render_options": options,
                   "text": render(w, q, **options), "proposal_refs": [e["id"] for e in w["entities"]],
                   "review_status": "quarantine", "generator": "root:r2-generator.1"}
            rows.append(row)
    return rows
