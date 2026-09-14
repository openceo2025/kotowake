"""Synthetic-only diagnostics; no dataset access."""
from copy import deepcopy
import inspect
import math

import pytest

from kotowake.v3.r3b import engine
from kotowake.v3.learning.execution import execute_heads


def raw():
    return {"complete": True, "seconds": 0.0, "labels": list("abcdef"),
            "names": ["first", "second"], "heads": {
                "name": [[float(i - 2), 0.0] for i in range(6)],
                "edge": [[float(6 - b) if a < b else -10.0 for b in range(6)] for a in range(6)],
                "anchor": [float(i) / 3 for i in range(6)],
                "focus": [5.0] + [0.0] * 6, "hops": [0.0, 1.0, -1.0, 2.0],
                "direct": [0.0, 1.0]}}


@pytest.mark.parametrize("temperature", [.5, 1., 2.])
def test_b_matches_analytic_average_and_a_is_unchanged(temperature):
    value = raw()
    before = deepcopy(value)
    result = engine.propose(value, temperature)
    old = execute_heads(tuple(value["labels"]), tuple(value["names"]), value["heads"], temperature)
    assert result["A"]["probabilities"] == old["mixture"]["probabilities"]
    expected = [0., 0.]
    for candidate in result["common"]["candidates"]:
        for i in candidate["refs"]:
            p = 1 / (1 + math.exp(-value["heads"]["name"][i][0]))
            for a, prob in enumerate((p, 1-p)):
                expected[a] += candidate["weight"] * prob / len(candidate["refs"])
    assert result["B"]["probabilities"] == pytest.approx(expected, abs=1e-12)
    assert result["B"]["factor_mode"] == "PROBABILISTIC"
    assert result["B"]["complete"]
    assert value == before


def test_c_keeps_common_state_and_is_separate_from_proposal():
    result = engine.propose(raw())
    before = deepcopy(result)
    c = engine.diagnose_gold_names(result["common"], [1] * 6)
    assert c["probabilities"] == pytest.approx([0, 1])
    assert c["source"] == "r3b.GOLD_NAME_DIAGNOSTIC_ONLY"
    assert result == before
    assert list(inspect.signature(engine.propose).parameters) == ["raw", "temperature"]


def test_c_with_argmax_names_reproduces_a():
    result = engine.propose(raw())
    c = engine.diagnose_gold_names(result["common"], result["common"]["world"]["name_indices"])
    assert c["probabilities"] == result["A"]["probabilities"]


def test_underflow_is_not_epsilon_repaired():
    value = raw()
    value["heads"]["name"][0] = [10000., -10000.]
    result = engine.propose(value)
    assert result["A"]["complete"]
    assert not result["B"]["complete"]
    assert result["B"]["unresolved_mass"] == 1


def test_encoder_failure_and_time_limit():
    result = engine.propose({"complete": False})
    assert not result["A"]["complete"] and not result["B"]["complete"]
    assert not engine.diagnose_gold_names(result["common"], [0]*6)["complete"]
    value = raw()
    value["seconds"] = 1000.
    result = engine.propose(value)
    assert not result["A"]["complete"] and not result["B"]["complete"]


@pytest.mark.parametrize("bad", [[True]*6, [2]*6, [0]*5, (0,)*6])
def test_c_rejects_invalid_assignment(bad):
    with pytest.raises(ValueError):
        engine.diagnose_gold_names({}, bad)
