"""Independent semantic round-trip checks for the restricted R2 templates.

This is not a general Japanese parser or a learned language-quality judge.
It shares neither rendering nor world-reference code with the generator.
Only the raw world, query and text are read; gold and proposal fields are not.
"""

from collections import Counter
import re


_QUOTED = r"([^『』\r\n]+)"
_HEADER = re.compile(
    r"これは架空の個体についての完全な記録です。名前の値は『" + _QUOTED
    + r"』、『" + _QUOTED + r"』の二つです。所有関係は以下に挙げるものだけです。"
)
_SOURCE = re.compile(r"\[出典:([^\[\]\r\n]+)\] (.+)")
_NAME = re.compile(r"識別呼称『" + _QUOTED + r"』の個体の名前は『" + _QUOTED + r"』です。")
_OWNS = re.compile(
    r"識別呼称『" + _QUOTED + r"』の個体が、識別呼称『" + _QUOTED + r"』の個体を所有しています。"
)
_ANCHOR = re.compile(r"起点は識別呼称『" + _QUOTED + r"』の個体です。")
_PATH = re.compile(
    r"起点から所有関係を所有者から所有対象の向きにちょうど([0-3])回たどって到達する個体のうち、"
    r"一つを指しています。0回の場合は起点そのものです。"
)
_FOCUS = re.compile(r"ここで指す個体は識別呼称『" + _QUOTED + r"』の個体に限定します。")
_QUESTION = "指している個体の名前は何ですか。記録だけでは名前が一つに定まらない場合は確認が必要です。"


def _plain(value):
    return (type(value) is str and bool(value) and value == value.strip()
            and not any(ord(c) < 32 for c in value))


def _quoted(value):
    return _plain(value) and not any(c in value for c in "『』")


def _expected(row):
    """Validate only this restricted input schema, independently of the oracle."""
    if type(row) is not dict or type(row.get("text")) is not str:
        return ("row_or_text_invalid",), None
    world, query = row.get("world"), row.get("query")
    if type(world) is not dict or set(world) != {"entities", "edges", "name_domain"}:
        return ("world_schema_invalid",), None
    entities, edges, domain = world["entities"], world["edges"], world["name_domain"]
    if (type(domain) is not list or len(domain) != 2
            or any(not _quoted(v) for v in domain) or len(set(domain)) != 2):
        return ("name_domain_invalid",), None
    if type(entities) is not list or len(entities) != 6:
        return ("entities_invalid",), None
    for entity in entities:
        if (type(entity) is not dict or set(entity) != {"id", "label", "name"}
                or not _plain(entity["id"]) or not _quoted(entity["label"])
                or not _quoted(entity["name"]) or entity["name"] not in domain):
            return ("entity_invalid",), None
    by_id = {e["id"]: e for e in entities}
    by_label = {e["label"]: e for e in entities}
    if len(by_id) != 6 or len(by_label) != 6:
        return ("entity_identity_ambiguous",), None
    if type(edges) is not list or len(edges) != 5:
        return ("edges_invalid",), None
    for edge in edges:
        if (type(edge) is not list or len(edge) != 2
                or any(not _plain(v) or v not in by_id for v in edge) or edge[0] == edge[1]):
            return ("edge_invalid",), None
    if len({tuple(e) for e in edges}) != 5:
        return ("edges_duplicate",), None
    remaining = set(by_id)
    while remaining:
        roots = {v for v in remaining if not any(b == v and a in remaining for a, b in edges)}
        if not roots:
            return ("ownership_not_dag",), None
        remaining -= roots
    if (type(query) is not dict or not {"anchor", "hops"} <= set(query)
            or not set(query) <= {"anchor", "hops", "focus"}
            or not _plain(query["anchor"]) or query["anchor"] not in by_id
            or type(query["hops"]) is not int or not 0 <= query["hops"] <= 3):
        return ("query_invalid",), None
    focus = query.get("focus")
    if focus is not None and (not _plain(focus) or focus not in by_id):
        return ("focus_invalid",), None
    reachable = {query["anchor"]}
    for _ in range(query["hops"]):
        reachable = {b for a, b in edges if a in reachable}
    if not reachable or (focus is not None and focus not in reachable):
        return ("query_reference_empty",), None
    facts = {("name", e["label"], e["name"]) for e in entities}
    facts.update(("owns", by_id[a]["label"], by_id[b]["label"]) for a, b in edges)
    return (), (set(domain), facts, by_id[query["anchor"]]["label"], query["hops"],
                None if focus is None else by_id[focus]["label"])


def review_surface(row) -> tuple[str, ...]:
    """Return issues, or () only when every restricted sentence matches its row.

    Fact order is immaterial. A repeated source is permitted only with the
    byte-identical statement; a new source repeating a fact is an extra record.
    Query order and the completeness/clarification wording are fixed templates.
    """
    issues, expected = _expected(row)
    if issues:
        return issues
    domain, facts, anchor, hops, focus = expected
    lines = row["text"].splitlines()
    issues = []
    if not lines:
        return ("text_empty",)
    header = _HEADER.fullmatch(lines[0])
    if header is None or len(set(header.groups())) != 2 or set(header.groups()) != domain:
        issues.append("header_or_name_domain_mismatch")
    index, sources, observed = 1, {}, Counter()
    while index < len(lines) and lines[index].startswith("[出典:"):
        source = _SOURCE.fullmatch(lines[index])
        if source is None or not _plain(source.group(1)):
            issues.append("source_syntax_invalid")
            index += 1
            continue
        sid, statement = source.groups()
        if sid in sources:
            if sources[sid] != statement:
                issues.append("source_conflict")
            index += 1
            continue
        sources[sid] = statement
        name = _NAME.fullmatch(statement)
        owns = _OWNS.fullmatch(statement)
        if name is not None:
            observed[("name", *name.groups())] += 1
        elif owns is not None:
            observed[("owns", *owns.groups())] += 1
        else:
            issues.append("fact_sentence_unrecognized")
        index += 1
    if set(observed) != facts:
        issues.append("facts_missing_or_extra")
    if any(count != 1 for count in observed.values()):
        issues.append("fact_repeated_with_new_source")

    def consume(pattern, values, issue):
        nonlocal index
        match = pattern.fullmatch(lines[index]) if index < len(lines) else None
        if match is None or match.groups() != values:
            issues.append(issue)
        index += 1

    consume(_ANCHOR, (anchor,), "query_anchor_mismatch")
    consume(_PATH, (str(hops),), "query_path_mismatch")
    if focus is not None:
        consume(_FOCUS, (focus,), "query_focus_mismatch")
    if index >= len(lines) or lines[index] != _QUESTION:
        issues.append("question_or_clarification_mismatch")
    index += 1
    if index != len(lines):
        issues.append("extra_or_missing_sentences")
    return tuple(dict.fromkeys(issues))


__all__ = ["review_surface"]
