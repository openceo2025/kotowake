"""Canonical AST for v2.

JIR is the human-readable boundary format.  The v2 AST is the canonical,
machine-comparable structure used for slot metrics, dataset records, and
future input-layer ranking/repair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..logic.atoms import Atom, Variable
from ..logic.engine import Condition
from ..logic.truth_values import TruthValue
from .parser import parse_document
from .schema import JirDocument


AstValue = str


@dataclass(frozen=True)
class AstAtom:
    predicate: str
    roles: tuple[tuple[str, AstValue], ...] = ()
    modality: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "roles", tuple(sorted(self.roles)))

    @classmethod
    def from_atom(cls, atom: Atom) -> "AstAtom":
        return cls(
            predicate=atom.predicate,
            roles=tuple((role, str(value)) for role, value in atom.args),
            modality=atom.modality,
        )

    def to_atom(self) -> Atom:
        args: dict[str, str | Variable] = {}
        for role, value in self.roles:
            if value.startswith("?") and len(value) > 1:
                args[role] = Variable(value[1:])
            else:
                args[role] = value
        return Atom.make(self.predicate, args, self.modality)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "predicate": self.predicate,
            "roles": dict(self.roles),
            "modality": self.modality,
        }

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "AstAtom":
        return cls(
            predicate=str(obj["predicate"]),
            roles=tuple((str(k), str(v)) for k, v in dict(obj.get("roles", {})).items()),
            modality=obj.get("modality"),
        )


@dataclass(frozen=True)
class AstLiteral:
    atom: AstAtom
    value: TruthValue
    mode: str = "asserted"

    @classmethod
    def from_condition(cls, condition: Condition) -> "AstLiteral":
        return cls(AstAtom.from_atom(condition.atom), condition.expected, condition.mode)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "atom": self.atom.to_jsonable(),
            "value": str(self.value),
            "mode": self.mode,
        }

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "AstLiteral":
        return cls(
            atom=AstAtom.from_jsonable(dict(obj["atom"])),
            value=TruthValue.from_text(str(obj["value"])),
            mode=str(obj.get("mode", "asserted")),
        )


@dataclass(frozen=True)
class AstFact:
    stmt_id: str
    literal: AstLiteral
    source_text: str = ""

    def content_key(self) -> tuple[Any, ...]:
        return ("fact", self.literal)


@dataclass(frozen=True)
class AstRule:
    stmt_id: str
    kind: str
    conditions: tuple[AstLiteral, ...]
    conclusion: AstLiteral
    source_text: str = ""

    def content_key(self) -> tuple[Any, ...]:
        return ("rule", self.kind, self.conditions, self.conclusion)


@dataclass(frozen=True)
class AstPriority:
    higher: str
    lower: str
    source_text: str = ""

    def content_key(self) -> tuple[Any, ...]:
        return ("priority", self.higher, self.lower)


@dataclass(frozen=True)
class AstQuery:
    stmt_id: str
    atom: AstAtom
    source_text: str = ""

    def content_key(self) -> tuple[Any, ...]:
        return ("query", self.atom)


@dataclass(frozen=True)
class AstQuantifiedQuery:
    stmt_id: str
    quantifier: str
    variable: str
    domain_predicate: str
    atom: AstAtom
    expected: TruthValue
    domain_role: str = "主体"
    source_text: str = ""

    def content_key(self) -> tuple[Any, ...]:
        return (
            "quantified_query",
            self.quantifier,
            self.variable,
            self.domain_predicate,
            self.domain_role,
            self.atom,
            self.expected,
        )


@dataclass(frozen=True)
class AstFocus:
    stmt_id: str
    literal: AstLiteral
    operator: str
    role: str = ""
    domain_predicate: str = ""
    source_text: str = ""
    kind: str = "限定"

    def content_key(self) -> tuple[Any, ...]:
        return (
            "focus",
            self.kind,
            self.literal,
            self.operator,
            self.role,
            self.domain_predicate,
        )


@dataclass(frozen=True)
class AstClosedWorld:
    stmt_id: str
    atom: AstAtom
    domain_predicate: str
    variable: str
    domain_role: str = "主体"
    source_text: str = ""

    def content_key(self) -> tuple[Any, ...]:
        return (
            "closed_world",
            self.atom,
            self.domain_predicate,
            self.variable,
            self.domain_role,
        )


@dataclass(frozen=True)
class AstDocument:
    facts: tuple[AstFact, ...] = ()
    rules: tuple[AstRule, ...] = ()
    priorities: tuple[AstPriority, ...] = ()
    queries: tuple[AstQuery, ...] = ()
    quantified_queries: tuple[AstQuantifiedQuery, ...] = ()
    focuses: tuple[AstFocus, ...] = ()
    closed_worlds: tuple[AstClosedWorld, ...] = ()
    holes: tuple[str, ...] = ()
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_jir(cls, doc: JirDocument) -> "AstDocument":
        return cls(
            facts=tuple(
                AstFact(
                    fact.stmt_id,
                    AstLiteral(AstAtom.from_atom(fact.atom), fact.value),
                    fact.source_text,
                )
                for fact in doc.facts
            ),
            rules=tuple(
                AstRule(
                    rule.stmt_id,
                    rule.kind,
                    tuple(AstLiteral.from_condition(c) for c in rule.conditions),
                    AstLiteral(AstAtom.from_atom(rule.conclusion), rule.value),
                    rule.source_text,
                )
                for rule in doc.rules
            ),
            priorities=tuple(
                AstPriority(priority.higher, priority.lower, priority.source_text)
                for priority in doc.priorities
            ),
            queries=tuple(
                AstQuery(query.stmt_id, AstAtom.from_atom(query.atom), query.source_text)
                for query in doc.queries
            ),
            quantified_queries=tuple(
                AstQuantifiedQuery(
                    query.stmt_id,
                    query.quantifier,
                    str(query.variable),
                    query.domain_predicate,
                    AstAtom.from_atom(query.atom),
                    query.expected,
                    query.domain_role,
                    query.source_text,
                )
                for query in doc.quantified_queries
            ),
            focuses=tuple(
                AstFocus(
                    focus.stmt_id,
                    AstLiteral(AstAtom.from_atom(focus.atom), focus.value),
                    focus.operator,
                    focus.role,
                    focus.domain_predicate,
                    focus.source_text,
                    focus.kind,
                )
                for focus in doc.focuses
            ),
            closed_worlds=tuple(
                AstClosedWorld(
                    closed.stmt_id,
                    AstAtom.from_atom(closed.atom),
                    closed.domain_predicate,
                    str(closed.variable),
                    closed.domain_role,
                    closed.source_text,
                )
                for closed in doc.closed_worlds
            ),
        )

    @classmethod
    def from_jir_text(cls, text: str) -> "AstDocument":
        return cls.from_jir(parse_document(text))

    def content_key(self, ignore_ids: bool = True) -> tuple[Any, ...]:
        if ignore_ids:
            return (
                tuple(f.content_key() for f in self.facts),
                tuple(r.content_key() for r in self.rules),
                tuple(p.content_key() for p in self.priorities),
                tuple(q.content_key() for q in self.queries),
                tuple(q.content_key() for q in self.quantified_queries),
                tuple(f.content_key() for f in self.focuses),
                tuple(c.content_key() for c in self.closed_worlds),
            )
        return (
            self.facts,
            self.rules,
            self.priorities,
            self.queries,
            self.quantified_queries,
            self.focuses,
            self.closed_worlds,
        )

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "facts": [
                {
                    "stmt_id": fact.stmt_id,
                    "literal": fact.literal.to_jsonable(),
                    "source_text": fact.source_text,
                }
                for fact in self.facts
            ],
            "rules": [
                {
                    "stmt_id": rule.stmt_id,
                    "kind": rule.kind,
                    "conditions": [c.to_jsonable() for c in rule.conditions],
                    "conclusion": rule.conclusion.to_jsonable(),
                    "source_text": rule.source_text,
                }
                for rule in self.rules
            ],
            "priorities": [
                {
                    "higher": priority.higher,
                    "lower": priority.lower,
                    "source_text": priority.source_text,
                }
                for priority in self.priorities
            ],
            "queries": [
                {
                    "stmt_id": query.stmt_id,
                    "atom": query.atom.to_jsonable(),
                    "source_text": query.source_text,
                }
                for query in self.queries
            ],
            "quantified_queries": [
                {
                    "stmt_id": query.stmt_id,
                    "quantifier": query.quantifier,
                    "variable": query.variable,
                    "domain_predicate": query.domain_predicate,
                    "atom": query.atom.to_jsonable(),
                    "expected": str(query.expected),
                    "domain_role": query.domain_role,
                    "source_text": query.source_text,
                }
                for query in self.quantified_queries
            ],
            "focuses": [
                {
                    "stmt_id": focus.stmt_id,
                    "literal": focus.literal.to_jsonable(),
                    "operator": focus.operator,
                    "role": focus.role,
                    "domain_predicate": focus.domain_predicate,
                    "source_text": focus.source_text,
                    "kind": focus.kind,
                }
                for focus in self.focuses
            ],
            "closed_worlds": [
                {
                    "stmt_id": closed.stmt_id,
                    "atom": closed.atom.to_jsonable(),
                    "domain_predicate": closed.domain_predicate,
                    "variable": closed.variable,
                    "domain_role": closed.domain_role,
                    "source_text": closed.source_text,
                }
                for closed in self.closed_worlds
            ],
            "holes": list(self.holes),
            "confidence": self.confidence,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "AstDocument":
        return cls(
            facts=tuple(
                AstFact(
                    str(item["stmt_id"]),
                    AstLiteral.from_jsonable(dict(item["literal"])),
                    str(item.get("source_text", "")),
                )
                for item in obj.get("facts", [])
            ),
            rules=tuple(
                AstRule(
                    str(item["stmt_id"]),
                    str(item["kind"]),
                    tuple(
                        AstLiteral.from_jsonable(dict(c))
                        for c in item.get("conditions", [])
                    ),
                    AstLiteral.from_jsonable(dict(item["conclusion"])),
                    str(item.get("source_text", "")),
                )
                for item in obj.get("rules", [])
            ),
            priorities=tuple(
                AstPriority(
                    str(item["higher"]),
                    str(item["lower"]),
                    str(item.get("source_text", "")),
                )
                for item in obj.get("priorities", [])
            ),
            queries=tuple(
                AstQuery(
                    str(item["stmt_id"]),
                    AstAtom.from_jsonable(dict(item["atom"])),
                    str(item.get("source_text", "")),
                )
                for item in obj.get("queries", [])
            ),
            quantified_queries=tuple(
                AstQuantifiedQuery(
                    str(item["stmt_id"]),
                    str(item["quantifier"]),
                    str(item["variable"]),
                    str(item["domain_predicate"]),
                    AstAtom.from_jsonable(dict(item["atom"])),
                    TruthValue.from_text(str(item["expected"])),
                    str(item.get("domain_role", "主体")),
                    str(item.get("source_text", "")),
                )
                for item in obj.get("quantified_queries", [])
            ),
            focuses=tuple(
                AstFocus(
                    str(item["stmt_id"]),
                    AstLiteral.from_jsonable(dict(item["literal"])),
                    str(item["operator"]),
                    str(item.get("role", "")),
                    str(item.get("domain_predicate", "")),
                    str(item.get("source_text", "")),
                    str(item.get("kind", "限定")),
                )
                for item in obj.get("focuses", [])
            ),
            closed_worlds=tuple(
                AstClosedWorld(
                    str(item["stmt_id"]),
                    AstAtom.from_jsonable(dict(item["atom"])),
                    str(item["domain_predicate"]),
                    str(item["variable"]),
                    str(item.get("domain_role", "主体")),
                    str(item.get("source_text", "")),
                )
                for item in obj.get("closed_worlds", [])
            ),
            holes=tuple(str(h) for h in obj.get("holes", [])),
            confidence=obj.get("confidence"),
            metadata=dict(obj.get("metadata", {})),
        )


def parse_ast(text: str) -> AstDocument:
    return AstDocument.from_jir_text(text)
