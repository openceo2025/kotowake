"""Finite typed variable domains for the V3 exact factor solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from .evidence import EvidenceState
from .types import Atom, SortId, SymbolId, VarId


def _require_tuple(value: object, label: str) -> tuple[object, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{label} must be a tuple")
    return value


@dataclass(frozen=True, slots=True)
class ValueVar:
    """A finite domain of values with one declared sort."""

    id: VarId
    sort: SortId
    domain: tuple[SymbolId, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.id, VarId):
            raise TypeError("value variable id must be VarId")
        if not isinstance(self.sort, SortId):
            raise TypeError("value variable sort must be SortId")
        domain = _require_tuple(self.domain, "value variable domain")
        if not domain:
            raise ValueError("value variable domain must be non-empty")
        for value in domain:
            if not isinstance(value, SymbolId):
                raise TypeError("value variable domain values must be SymbolId")
        if len(set(domain)) != len(domain):
            raise ValueError("value variable domain must not contain duplicates")


@dataclass(frozen=True, slots=True)
class EvidenceVar:
    """A variable whose values are the fixed four evidence states."""

    id: VarId
    atom: Atom

    def __post_init__(self) -> None:
        if not isinstance(self.id, VarId):
            raise TypeError("evidence variable id must be VarId")
        if not isinstance(self.atom, Atom):
            raise TypeError("evidence variable atom must be Atom")

    @property
    def domain(self) -> tuple[EvidenceState, ...]:
        """Return the only legal evidence-domain ordering."""

        return (
            EvidenceState.N,
            EvidenceState.T,
            EvidenceState.F,
            EvidenceState.B,
        )


GraphVar: TypeAlias = ValueVar | EvidenceVar
AssignmentValue: TypeAlias = SymbolId | EvidenceState


__all__ = [
    "AssignmentValue",
    "EvidenceVar",
    "GraphVar",
    "ValueVar",
]
