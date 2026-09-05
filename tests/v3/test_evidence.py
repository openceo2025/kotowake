from __future__ import annotations

import math

import pytest

from kotowake.v3.core.evidence import Belief4, EvidenceState, join_states, negate_state


JOIN_TABLE = {
    (EvidenceState.N, EvidenceState.N): EvidenceState.N,
    (EvidenceState.N, EvidenceState.T): EvidenceState.T,
    (EvidenceState.N, EvidenceState.F): EvidenceState.F,
    (EvidenceState.N, EvidenceState.B): EvidenceState.B,
    (EvidenceState.T, EvidenceState.N): EvidenceState.T,
    (EvidenceState.T, EvidenceState.T): EvidenceState.T,
    (EvidenceState.T, EvidenceState.F): EvidenceState.B,
    (EvidenceState.T, EvidenceState.B): EvidenceState.B,
    (EvidenceState.F, EvidenceState.N): EvidenceState.F,
    (EvidenceState.F, EvidenceState.T): EvidenceState.B,
    (EvidenceState.F, EvidenceState.F): EvidenceState.F,
    (EvidenceState.F, EvidenceState.B): EvidenceState.B,
    (EvidenceState.B, EvidenceState.N): EvidenceState.B,
    (EvidenceState.B, EvidenceState.T): EvidenceState.B,
    (EvidenceState.B, EvidenceState.F): EvidenceState.B,
    (EvidenceState.B, EvidenceState.B): EvidenceState.B,
}


@pytest.mark.parametrize("state", list(EvidenceState))
def test_evidence_state_has_fixed_bits_and_double_negation(state: EvidenceState) -> None:
    assert state.value in {(0, 0), (1, 0), (0, 1), (1, 1)}
    assert negate_state(negate_state(state)) is state


@pytest.mark.parametrize(("left", "right", "expected"), [(left, right, expected) for (left, right), expected in JOIN_TABLE.items()])
def test_complete_evidence_join_table(left: EvidenceState, right: EvidenceState, expected: EvidenceState) -> None:
    assert join_states(left, right) is expected


@pytest.mark.parametrize("left", list(EvidenceState))
@pytest.mark.parametrize("middle", list(EvidenceState))
@pytest.mark.parametrize("right", list(EvidenceState))
def test_evidence_join_is_commutative_associative_idempotent_with_unknown_identity(
    left: EvidenceState,
    middle: EvidenceState,
    right: EvidenceState,
) -> None:
    assert join_states(left, right) is join_states(right, left)
    assert join_states(join_states(left, middle), right) is join_states(left, join_states(middle, right))
    assert join_states(left, left) is left
    assert join_states(left, EvidenceState.N) is left


@pytest.mark.parametrize("state", list(EvidenceState))
def test_belief_from_state_is_deterministic_and_preserves_state_support(state: EvidenceState) -> None:
    belief = Belief4.from_state(state)

    assert belief == Belief4.from_state(state)
    assert belief.negated().negated() == belief
    assert belief.positive_support == (1.0 if state in {EvidenceState.T, EvidenceState.B} else 0.0)
    assert belief.negative_support == (1.0 if state in {EvidenceState.F, EvidenceState.B} else 0.0)
    assert belief.ignorance == (1.0 if state is EvidenceState.N else 0.0)
    assert belief.conflict == (1.0 if state is EvidenceState.B else 0.0)


def test_belief_negation_swaps_true_and_false_mass_only() -> None:
    belief = Belief4(0.1, 0.2, 0.3, 0.4)

    assert belief.negated() == Belief4(0.1, 0.3, 0.2, 0.4)
    assert belief.negated().negated() == belief


@pytest.mark.parametrize(
    "values",
    [
        (-0.1, 0.5, 0.3, 0.3),
        (math.nan, 0.0, 0.0, 1.0),
        (math.inf, 0.0, 0.0, 1.0),
        (0.0, math.inf, 0.0, 0.0),
        (0.2, 0.2, 0.2, 0.2),
        (1.0, 0.0, 0.0, 1.0e-9),
    ],
)
def test_belief_rejects_negative_nonfinite_and_off_sum_probabilities(values: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        Belief4(*values)


@pytest.mark.parametrize("value", [1, True, "0.0", None])
def test_belief_rejects_non_float_probability_values(value: object) -> None:
    with pytest.raises(TypeError):
        Belief4(value, 0.0, 0.0, 0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [EvidenceState.N, "N", None])
def test_evidence_functions_reject_unknown_state_wrappers(value: object) -> None:
    if isinstance(value, EvidenceState):
        assert negate_state(value) is EvidenceState.N
    else:
        with pytest.raises(TypeError):
            negate_state(value)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            join_states(EvidenceState.N, value)  # type: ignore[arg-type]
