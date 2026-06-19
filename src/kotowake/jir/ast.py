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

    @classmethod
    def from_condition(cls, condition: Condition) -> "AstLiteral":
        return cls(AstAtom.from_atom(condition.atom), condition.expected)

    def to_jsonable(self) -> dict[str, Any]:
        return {"atom": self.atom.to_jsonable(), "value": str(self.value)}

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "AstLiteral":
        return cls(
            atom=AstAtom.from_jsonable(dict(obj["atom"])),
            value=TruthValue.from_text(str(obj["value"])),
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
class AstDocument:
    facts: tuple[AstFact, ...] = ()
    rules: tuple[AstRule, ...] = ()
    priorities: tuple[AstPriority, ...] = ()
    queries: tuple[AstQuery, ...] = ()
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
            )
        return (
            self.facts,
            self.rules,
            self.priorities,
            self.queries,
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
            holes=tuple(str(h) for h in obj.get("holes", [])),
            confidence=obj.get("confidence"),
            metadata=dict(obj.get("metadata", {})),
        )


def parse_ast(text: str) -> AstDocument:
    return AstDocument.from_jir_text(text)
