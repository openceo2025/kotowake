"""Execution tests: synthetic head logits, no sealed evaluation rows."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import json
import math
from types import SimpleNamespace

import pytest

from kotowake.v3.learning import execution
from kotowake.v3.learning.execution import execute_heads
from kotowake.v3.core import FactorGraph, NumericalInferenceError
from kotowake.v3.research_data.world_reference import evaluate_world


LABELS = ("a", "b", "c", "d", "e", "f")
NAMES = ("Z-name", "A-name")
EDGES = ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4))
NAME_INDICES = (0, 0, 1, 1, 0, 1)


def heads(name_indices=NAME_INDICES, edges=EDGES):
    scores = [[-20.0] * 6 for _ in range(6)]
    for index, (a, b) in enumerate(edges):
        scores[a][b] = float(20 - index)
    return {"name": [[10.0 if column == value else -10.0 for column in range(2)] for value in name_indices],
            "edge": scores, "anchor": [20.0] + [-20.0] * 5,
            "focus": [20.0] + [-20.0] * 6, "hops": [-20.0, 20.0, -20.0, -20.0],
            "direct": [2.0, 0.0]}


def reference_candidates(predicted_world, focus):
    raw = {"entities": [{"id": str(index), "label": label,
                          "name": predicted_world["names"][predicted_world["name_indices"][index]]}
                         for index, label in enumerate(predicted_world["labels"])],
           "edges": [[str(a), str(b)] for a, b in predicted_world["edges"]]}
    result = {}
    for anchor in range(6):
        for hops in range(4):
            try:
                answer = evaluate_world(raw, {"anchor": str(anchor), "hops": hops,
                                              "focus": None if focus is None else str(focus)})
            except ValueError:
                continue
            result[(anchor, hops)] = answer
    return result


def test_top1_executes_two_variable_name_factor_and_keeps_inventory_order():
    result = execute_heads(LABELS, NAMES, heads())
    assert result["world"]["name_indices"] == list(NAME_INDICES)
    assert result["world"]["edges"] == [list(edge) for edge in EDGES]
    assert result["focus"] is None
    assert result["top1"]["probabilities"] == [0.5, 0.5]
    assert result["top1"]["raw_route"] == "CLARIFY"
    assert result["top1"]["complete"] is True
    assert result["traces"]["top1_candidate_id"] == "a0.h1"
    top_trace = result["traces"]["top1"]["candidates"][0]["inference"]["trace"]
    assert top_trace["total_assignment_count"] == 12
    assert top_trace["feasible_assignment_count"] == 2
    assert top_trace["factor_uses"][0]["origin"]["source_id"]["value"] == "r3.predicted_world"


def test_all_same_names_answer_even_when_referents_and_queries_differ():
    result = execute_heads(LABELS, NAMES, heads(name_indices=(1,) * 6))
    for arm in ("top1", "mixture"):
        assert result[arm]["probabilities"] == pytest.approx([0.0, 1.0], abs=1e-12)
        assert result[arm]["raw_route"] == "ANSWER"
        assert result[arm]["complete"] is True
    assert len(result["candidates"]) > 1


@pytest.mark.parametrize("temperature", (0.5, 1, 2.0))
def test_every_candidate_and_mixture_match_independent_world_reference(temperature):
    values = heads()
    values["anchor"] = [2.0, 1.0, 0.0, -1.0, -2.0, -3.0]
    values["hops"] = [0.0, 2.0, -1.0, -2.0]
    result = execute_heads(LABELS, NAMES, values, temperature)
    independent = reference_candidates(result["world"], result["focus"])
    actual = {(candidate["anchor"], candidate["hops"]): candidate for candidate in result["candidates"]}
    assert actual.keys() == independent.keys()
    assert 0 < len(actual) <= 24
    logits = {key: (values["anchor"][key[0]] + values["hops"][key[1]]) / temperature for key in independent}
    denominator = sum(math.exp(value) for value in logits.values())
    expected = [0.0, 0.0]
    for key, answer in independent.items():
        expected_weight = math.exp(logits[key]) / denominator
        assert actual[key]["refs"] == [int(ref) for ref in answer.refs]
        assert actual[key]["weight"] == pytest.approx(expected_weight, abs=1e-12)
        distribution = dict(zip(answer.names, answer.probabilities))
        for index, name in enumerate(NAMES):
            expected[index] += expected_weight * float(distribution.get(name, 0))
    assert result["mixture"]["probabilities"] == pytest.approx(expected, abs=1e-12)
    assert sum(Fraction(*item["weight_fraction"]) for item in result["candidates"]) == 1
    assert result["mixture"]["unresolved_mass"] == 0.0


def test_diamond_duplicate_paths_do_not_add_referent_votes():
    result = execute_heads(LABELS, NAMES, heads())
    candidate = next(item for item in result["candidates"] if (item["anchor"], item["hops"]) == (0, 2))
    assert candidate["refs"] == [3]
    assert candidate["frontiers"] == [[0], [1, 2], [3]]
    assert next(item for item in result["traces"]["mixture"]["candidates"] if item["candidate_id"] == "a0.h2")["inference"]["trace"]["feasible_assignment_count"] == 1


def test_focus_masks_queries_before_softmax_and_keeps_every_valid_query():
    values = heads()
    values["focus"] = [-10.0] * 7
    values["focus"][4] = 10.0  # Focus inventory index 3, not index 4.
    result = execute_heads(LABELS, NAMES, values)
    assert result["focus"] == 3
    assert all(item["refs"] == [3] for item in result["candidates"])
    assert {(item["anchor"], item["hops"]) for item in result["candidates"]} == set(reference_candidates(result["world"], 3))
    assert result["mixture"]["probabilities"] == pytest.approx([0.0, 1.0], abs=1e-12)


def test_greedy_edge_decode_rejects_self_edges_and_cycles():
    values = heads(edges=())
    ranked = ((0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5))
    for index, (a, b) in enumerate(ranked):
        values["edge"][a][b] = float(30 - index)
    for index in range(6):
        values["edge"][index][index] = 1000.0
    result = execute_heads(LABELS, NAMES, values)
    assert result["world"]["edges"] == [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]


def test_ties_are_inventory_order_and_endpoint_order():
    values = {"name": [[0.0, 0.0] for _ in range(6)], "edge": [[0.0] * 6 for _ in range(6)],
              "anchor": [0.0] * 6, "focus": [0.0] * 7, "hops": [0.0] * 4, "direct": [0.0, 0.0]}
    result = execute_heads(LABELS, NAMES, values)
    assert result["world"]["name_indices"] == [0] * 6
    assert result["world"]["edges"] == [[0, index] for index in range(1, 6)]
    assert result["focus"] is None
    assert result["traces"]["top1_candidate_id"] == "a0.h0"


def test_top1_distribution_is_temperature_invariant_and_direct_is_scaled():
    values = heads()
    first = execute_heads(LABELS, NAMES, values, 0.5)
    second = execute_heads(LABELS, NAMES, values, 2.0)
    assert first["top1"] == second["top1"]
    assert first["traces"]["top1_candidate_id"] == second["traces"]["top1_candidate_id"]
    assert second["direct"]["probabilities"][0] == pytest.approx(math.exp(1) / (1 + math.exp(1)))
    assert first["direct"]["probabilities"][0] > second["direct"]["probabilities"][0]


@pytest.mark.parametrize("key", ("name", "edge", "anchor", "focus", "hops"))
@pytest.mark.parametrize("bad", (math.nan, math.inf, -math.inf))
def test_nonfinite_structure_fails_both_structured_arms_but_not_direct(key, bad):
    values = heads()
    if key in ("name", "edge"):
        values[key][0][0] = bad
    else:
        values[key][0] = bad
    result = execute_heads(LABELS, NAMES, values)
    assert result["direct"]["complete"] is True
    for arm in ("top1", "mixture"):
        assert result[arm]["complete"] is False
        assert result[arm]["unresolved_mass"] == 1.0
        assert result[arm]["probabilities"] == [0.0, 0.0]
    json.dumps(result, allow_nan=False)


def test_direct_numerical_failure_does_not_poison_structural_execution():
    values = heads()
    values["direct"][0] = math.nan
    result = execute_heads(LABELS, NAMES, values)
    assert result["direct"]["complete"] is False
    assert result["top1"]["complete"] is result["mixture"]["complete"] is True


def test_conditional_softmax_underflow_does_not_renormalize_away_valid_queries():
    values = heads()
    values["anchor"] = [0.0] + [-1000.0] * 5
    result = execute_heads(LABELS, NAMES, values)
    assert len(result["candidates"]) > 1
    assert result["direct"]["complete"] is True
    assert not result["top1"]["complete"] and not result["mixture"]["complete"]
    assert result["mixture"]["unresolved_mass"] == 1.0


@pytest.mark.parametrize("key,value", (("max_candidates", 1), ("assignments_per_candidate", 11), ("assignments_total", 11)))
def test_structural_preflight_limits_make_no_solver_calls(monkeypatch, key, value):
    monkeypatch.setattr(execution, "INFERENCE_LIMITS", dict(execution.INFERENCE_LIMITS, **{key: value}))
    monkeypatch.setattr(execution, "evaluate_batch", lambda *a, **kw: pytest.fail("solver called past preflight"))
    result = execute_heads(LABELS, NAMES, heads())
    assert result["direct"]["complete"] is True
    assert result["top1"]["complete"] is result["mixture"]["complete"] is False


def test_time_limit_is_shared_without_destroying_timely_direct_output(monkeypatch):
    ticks = iter((0.0, 0.0, 0.0, 0.0, 31.0))
    monkeypatch.setattr(execution, "time", SimpleNamespace(perf_counter=lambda: next(ticks, 31.0)))
    result = execute_heads(LABELS, NAMES, heads())
    assert result["direct"]["complete"] is True
    assert result["top1"]["complete"] is result["mixture"]["complete"] is False
    assert result["traces"]["structural_failure"] == "QUESTION_TIME_LIMIT"


def test_post_solver_time_limit_keeps_raw_trace_but_never_answers(monkeypatch):
    elapsed = [0.0]
    monkeypatch.setattr(execution, "time", SimpleNamespace(perf_counter=lambda: elapsed[0]))
    original = execution.evaluate_batch
    calls = [0]
    def delayed(*args, **kwargs):
        result = original(*args, **kwargs)
        calls[0] += 1
        if calls[0] == 2:
            elapsed[0] = 31.0
        return result
    monkeypatch.setattr(execution, "evaluate_batch", delayed)
    result = execute_heads(LABELS, NAMES, heads())
    assert result["top1"]["complete"] is result["mixture"]["complete"] is False
    assert result["traces"]["mixture"]["unresolved_mass"]["numerator"] == 0
    assert result["mixture"]["unresolved_mass"] == 1.0
    assert result["mixture"]["raw_route"] == result["traces"]["mixture"]["route"]


def test_failed_candidate_preserves_partial_mixture_mass_atomically(monkeypatch):
    original = execution.evaluate_batch
    calls = [0]
    def corrupt_one_candidate(batch, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            items = list(batch.candidates)
            candidate = items[0]
            factor = replace(candidate.graph.factors[0], log_potential=(-math.inf,) * 12)
            items[0] = replace(candidate, graph=FactorGraph(candidate.graph.variables, (factor,)))
            batch = replace(batch, candidates=tuple(items))
        return original(batch, **kwargs)
    monkeypatch.setattr(execution, "evaluate_batch", corrupt_one_candidate)
    result = execute_heads(LABELS, NAMES, heads())
    assert result["top1"]["complete"] is result["mixture"]["complete"] is False
    assert result["mixture"]["unresolved_mass"] > 0
    assert sum(result["mixture"]["probabilities"]) == pytest.approx(1 - result["mixture"]["unresolved_mass"], abs=1e-12)
    assert result["traces"]["mixture"]["candidates"][0]["status"] == "INCONSISTENT"


def test_known_numerical_solver_error_is_incomplete(monkeypatch):
    def failed(*args, **kwargs):
        raise NumericalInferenceError("injected numerical failure")
    monkeypatch.setattr(execution, "evaluate_batch", failed)
    result = execute_heads(LABELS, NAMES, heads())
    assert result["top1"]["complete"] is result["mixture"]["complete"] is False
    assert "injected numerical failure" in result["traces"]["structural_failure"]


def test_unexpected_implementation_exception_is_not_hidden(monkeypatch):
    def failed(*args, **kwargs):
        raise RuntimeError("programming bug")
    monkeypatch.setattr(execution, "evaluate_batch", failed)
    with pytest.raises(RuntimeError, match="programming bug"):
        execute_heads(LABELS, NAMES, heads())


@pytest.mark.parametrize("bad", (True, False, 0, -1.0, math.inf, math.nan, "1"))
def test_invalid_temperature_is_rejected(bad):
    with pytest.raises(ValueError):
        execute_heads(LABELS, NAMES, heads(), bad)


def test_invalid_shapes_inventories_and_hidden_head_fields_are_rejected():
    cases = []
    values = heads(); values["name"][0] = [0.0]; cases.append(values)
    values = heads(); values["anchor"][0] = 1; cases.append(values)
    values = heads(); values["world"] = {}; cases.append(values)
    values = heads(); values["edge"] = tuple(values["edge"]); cases.append(values)
    for values in cases:
        with pytest.raises((TypeError, ValueError)):
            execute_heads(LABELS, NAMES, values)
    for labels, names in ((list(LABELS), NAMES), (LABELS[:-1], NAMES), (("a",) * 6, NAMES),
                          (LABELS, ("same", "same")), (LABELS, ("", "name"))):
        with pytest.raises((TypeError, ValueError)):
            execute_heads(labels, names, heads())


def test_trace_is_json_serializable_and_inputs_are_unchanged():
    values = heads()
    original = deepcopy(values)
    result = execute_heads(LABELS, NAMES, values)
    encoded = json.dumps(result, allow_nan=False)
    assert values == original
    decoded = json.loads(encoded)
    assert decoded["traces"]["conditional_on_decoded_world_and_focus"] is True
    assert decoded["traces"]["world_confidence"] is None
    assert decoded["traces"]["mixture"]["candidates"]
    assert len(decoded["traces"]["factors"]) == len(result["candidates"])
