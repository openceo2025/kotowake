"""Gold-free fact extraction/assembly; gold is accessible only to scoring."""
from hashlib import sha256
import re


def extract(text):
    facts = []
    seen = {}
    for line in text.splitlines():
        if not line.startswith("[出典:"):
            continue
        match = re.fullmatch(r"\[出典:([^\]\s]+)\] (.+)", line)
        if match is None:
            raise ValueError("malformed source line")
        source, fact = match.groups()
        if source in seen:
            if seen[source] != fact:
                raise ValueError("source reused for different text")
            continue
        seen[source] = fact
        facts.append({"source": source, "text": fact})
    if not facts:
        raise ValueError("no source facts")
    return facts


def assemble(predictions):
    """Retain every name pair; never silently replace a competing name."""
    sources, names, edges = {}, set(), set()
    for record in predictions:
        source, fact = record["source"], tuple(record["fact"])
        if (len(fact) != 3 or fact[0] not in ("Name", "Owns")
                or any(not isinstance(x, str) or not x for x in fact)):
            raise ValueError("invalid typed fact")
        if source in sources and sources[source] != fact:
            raise ValueError("source reused for different meaning")
        sources[source] = fact
        (names if fact[0] == "Name" else edges).add(fact[1:])
    competing = {}
    for entity, value in names:
        competing.setdefault(entity, set()).add(value)
    conflicts = sorted(k for k, values in competing.items() if len(values) > 1)
    return {"names": [list(v) for v in sorted(names)], "edges": [list(v) for v in sorted(edges)],
            "sources": {k: list(v) for k, v in sorted(sources.items())}, "name_conflicts": conflicts}


def score_world(predicted, gold_world):
    """Scorer-only gold translation, called AFTER prediction artifact is saved."""
    labels = {e["id"]: e["label"] for e in gold_world["entities"]}
    expected_names = sorted([e["label"], e["name"]] for e in gold_world["entities"])
    expected_edges = sorted([labels[a], labels[b]] for a, b in gold_world["edges"])
    expected_sources = {}
    for entity, value in expected_names:
        text = f"識別呼称『{entity}』の個体の名前は『{value}』です。"
        expected_sources["s" + sha256(text.encode()).hexdigest()[:12]] = ["Name", entity, value]
    for owner, owned in expected_edges:
        text = f"識別呼称『{owner}』の個体が、識別呼称『{owned}』の個体を所有しています。"
        expected_sources["s" + sha256(text.encode()).hexdigest()[:12]] = ["Owns", owner, owned]
    names = predicted["names"] == expected_names and not predicted["name_conflicts"]
    edges = predicted["edges"] == expected_edges
    sources = predicted["sources"] == expected_sources
    return {"names_exact": bool(names), "edges_exact": edges, "sources_exact": sources,
            "document_exact": bool(names and edges and sources)}
