"""JIR normalization helpers."""

from __future__ import annotations

from .schema import (
    FactStatement,
    JirDocument,
    PriorityStatement,
    QueryStatement,
    RuleStatement,
)


def canonicalize_statement_ids(doc: JirDocument) -> JirDocument:
    """Return a document with local, deterministic statement IDs.

    Generated training examples often contain global IDs such as F387 or R467.
    Those IDs are bookkeeping, not semantic content.  If they are kept in the
    target sequence, teacher forcing can leak the sample identity through the
    decoder prefix and inflate loss/accuracy without improving translation.
    """

    id_map: dict[str, str] = {}

    facts = []
    for i, fact in enumerate(doc.facts, start=1):
        new_id = f"F{i}"
        id_map[fact.stmt_id] = new_id
        facts.append(FactStatement(new_id, fact.atom, fact.value, fact.source_text))

    rules = []
    for i, rule in enumerate(doc.rules, start=1):
        new_id = f"R{i}"
        id_map[rule.stmt_id] = new_id
        rules.append(
            RuleStatement(
                new_id,
                rule.kind,
                rule.conditions,
                rule.conclusion,
                rule.value,
                rule.source_text,
            )
        )

    queries = []
    for i, query in enumerate(doc.queries, start=1):
        new_id = f"Q{i}"
        id_map[query.stmt_id] = new_id
        queries.append(QueryStatement(new_id, query.atom, query.source_text))

    priorities = tuple(
        PriorityStatement(
            id_map.get(priority.higher, priority.higher),
            id_map.get(priority.lower, priority.lower),
            priority.source_text,
        )
        for priority in doc.priorities
    )

    return JirDocument(
        facts=tuple(facts),
        rules=tuple(rules),
        priorities=priorities,
        queries=tuple(queries),
    )
