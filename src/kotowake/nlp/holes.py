"""Hole proposals for omitted Japanese arguments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..jir.parser import parse_document
from ..logic.atoms import Atom


@dataclass(frozen=True)
class HoleProposal:
    hole_id: str
    statement_id: str
    predicate: str
    role: str
    reason: str
    candidates: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.hole_id,
            "statement_id": self.statement_id,
            "predicate": self.predicate,
            "role": self.role,
            "reason": self.reason,
            "candidates": list(self.candidates),
        }

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "HoleProposal":
        return cls(
            hole_id=str(obj["id"]),
            statement_id=str(obj["statement_id"]),
            predicate=str(obj["predicate"]),
            role=str(obj["role"]),
            reason=str(obj["reason"]),
            candidates=tuple(str(x) for x in obj.get("candidates", [])),
        )


SUBJECT_REQUIRED = frozenset(
    {
        "提出する",
        "確認する",
        "承認する",
        "修正する",
        "記録する",
        "送る",
        "渡す",
        "報告する",
        "開始する",
        "完了する",
        "公開する",
        "入室する",
        "参加する",
    }
)
OBJECT_REQUIRED = frozenset(
    {
        "提出する",
        "確認する",
        "承認する",
        "修正する",
        "記録する",
        "送る",
        "渡す",
        "報告する",
        "公開する",
    }
)


def propose_holes_from_jir(jir_text: str) -> tuple[HoleProposal, ...]:
    doc = parse_document(jir_text)
    holes: list[HoleProposal] = []
    counter = 1
    statements = [
        *((fact.stmt_id, fact.atom) for fact in doc.facts),
        *((query.stmt_id, query.atom) for query in doc.queries),
    ]
    for stmt_id, atom in statements:
        for role in _missing_roles(atom):
            holes.append(
                HoleProposal(
                    f"H{counter}",
                    stmt_id,
                    atom.predicate,
                    role,
                    _reason(atom, role),
                )
            )
            counter += 1
    return tuple(holes)


def _missing_roles(atom: Atom) -> tuple[str, ...]:
    roles = {role for role, _value in atom.args}
    missing: list[str] = []
    if atom.predicate in SUBJECT_REQUIRED and "主体" not in roles:
        missing.append("主体")
    if atom.predicate in OBJECT_REQUIRED and "対象" not in roles:
        missing.append("対象")
    return tuple(missing)


def _reason(atom: Atom, role: str) -> str:
    return f"{atom.predicate} は通常 {role} を要求するが、自然文では省略されている可能性がある"
