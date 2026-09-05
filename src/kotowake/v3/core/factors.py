"""Factor provenance primitives; factor tables and inference begin in M1."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .types import SourceId


class FactorMode(Enum):
    """How a factor entered the semantic graph."""

    DEDUCTIVE = "deductive"
    OBSERVATIONAL = "observational"
    PROBABILISTIC = "probabilistic"
    ABDUCTIVE = "abductive"


@dataclass(frozen=True, slots=True)
class FactorOrigin:
    """Source and dependence information needed before factors may be combined."""

    source_id: SourceId
    mode: FactorMode
    dependence_group: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, SourceId):
            raise TypeError("factor source_id must be SourceId")
        if not isinstance(self.mode, FactorMode):
            raise TypeError("factor mode must be FactorMode")
        if not isinstance(self.dependence_group, str):
            raise TypeError("factor dependence_group must be str")
        if not self.dependence_group or self.dependence_group != self.dependence_group.strip():
            raise ValueError("factor dependence_group must be non-empty and already trimmed")


__all__ = ["FactorMode", "FactorOrigin"]
