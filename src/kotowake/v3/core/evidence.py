"""Four-state evidence algebra and uncertain belief over those states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class EvidenceState(Enum):
    """Positive and negative deterministic evidence bits."""

    N = (0, 0)
    T = (1, 0)
    F = (0, 1)
    B = (1, 1)


def _require_state(value: object, label: str) -> EvidenceState:
    if not isinstance(value, EvidenceState):
        raise TypeError(f"{label} must be EvidenceState")
    return value


def negate_state(state: EvidenceState) -> EvidenceState:
    """Swap positive and negative evidence while preserving unknown/conflict."""

    checked = _require_state(state, "state")
    positive, negative = checked.value
    return EvidenceState((negative, positive))


def join_states(left: EvidenceState, right: EvidenceState) -> EvidenceState:
    """Coordinate-wise evidence join with unknown as the identity."""

    checked_left = _require_state(left, "left")
    checked_right = _require_state(right, "right")
    left_positive, left_negative = checked_left.value
    right_positive, right_negative = checked_right.value
    return EvidenceState((max(left_positive, right_positive), max(left_negative, right_negative)))


def _require_probability(value: object, label: str) -> float:
    if not isinstance(value, float) or isinstance(value, bool):
        raise TypeError(f"{label} must be float")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return value


@dataclass(frozen=True, slots=True)
class Belief4:
    """A normalized probability distribution over N, T, F, and B evidence."""

    p_n: float
    p_t: float
    p_f: float
    p_b: float

    SUM_TOLERANCE = 1e-12

    def __post_init__(self) -> None:
        values = (
            _require_probability(self.p_n, "p_n"),
            _require_probability(self.p_t, "p_t"),
            _require_probability(self.p_f, "p_f"),
            _require_probability(self.p_b, "p_b"),
        )
        if abs(sum(values) - 1.0) > self.SUM_TOLERANCE:
            raise ValueError("Belief4 probabilities must sum to 1 within tolerance")

    @classmethod
    def from_state(cls, state: EvidenceState) -> Belief4:
        """Construct the deterministic belief concentrated on one evidence state."""

        checked = _require_state(state, "state")
        if checked is EvidenceState.N:
            return cls(1.0, 0.0, 0.0, 0.0)
        if checked is EvidenceState.T:
            return cls(0.0, 1.0, 0.0, 0.0)
        if checked is EvidenceState.F:
            return cls(0.0, 0.0, 1.0, 0.0)
        return cls(0.0, 0.0, 0.0, 1.0)

    def negated(self) -> Belief4:
        """Swap true-only and false-only mass, preserving unknown/conflict mass."""

        return Belief4(self.p_n, self.p_f, self.p_t, self.p_b)

    @property
    def positive_support(self) -> float:
        return self.p_t + self.p_b

    @property
    def negative_support(self) -> float:
        return self.p_f + self.p_b

    @property
    def ignorance(self) -> float:
        return self.p_n

    @property
    def conflict(self) -> float:
        return self.p_b


__all__ = ["Belief4", "EvidenceState", "join_states", "negate_state"]
