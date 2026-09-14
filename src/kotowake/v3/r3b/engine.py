"""Hold decoded relations/query weights fixed and vary only name commitment.

A/B never accept gold. C has a separate, explicitly diagnostic entry point.
The conditional factorization is a model assumption, not a claim about language.
"""
from fractions import Fraction
import math
import time

from ..learning.execution import (
    execute_heads, INFERENCE_LIMITS, _softmax, _ExecutionFailure,
    _failed, _from_mixture, _json,
)
from ..connection.mixture import AnswerBatch, Interpretation, evaluate_batch
from ..core import (
    FactorGraph, FactorId, FactorMode, FactorOrigin, NumericalInferenceError,
    SortId, SourceId, SymbolId, TableFactor, ValueQuery, ValueVar, VarId,
)


def _integrate(common, logs, source, mode):
    """One normalized joint referent/name factor per unchanged interpretation."""
    start = time.perf_counter()
    limits = INFERENCE_LIMITS
    if not common.get("complete"):
        return _failed("COMMON_SEARCH_INCOMPLETE")
    candidates = common["candidates"]
    if not candidates or len(candidates) > limits["max_candidates"]:
        return _failed("CANDIDATE_LIMIT")
    if 12 > limits["assignments_per_candidate"] or 12 * len(candidates) > limits["assignments_total"]:
        return _failed("ASSIGNMENT_LIMIT")
    referent = ValueVar(VarId("referent"), SortId("entity"),
                       tuple(SymbolId(f"entity.{i}") for i in range(6)))
    answer = ValueVar(VarId("answer_name"), SortId("name"),
                     (SymbolId("name.0"), SymbolId("name.1")))
    interpretations = []
    for candidate in candidates:
        identifier = f"a{candidate['anchor']}.h{candidate['hops']}"
        table = tuple(logs[i][a] if i in candidate["refs"] else -math.inf
                      for i in range(6) for a in range(2))
        factor = TableFactor(FactorId("r3b." + identifier), (referent.id, answer.id), table,
                             FactorOrigin(SourceId(source), mode, "r3b." + identifier))
        interpretations.append(Interpretation(
            identifier, FactorGraph((referent, answer), (factor,)), ValueQuery(answer),
            Fraction(*candidate["weight_fraction"])))
    try:
        result = evaluate_batch(AnswerBatch("r3b.name", tuple(interpretations), True),
                                max_assignments=limits["assignments_per_candidate"],
                                max_total_assignments=limits["assignments_total"])
    except NumericalInferenceError as error:
        return _failed(str(error))
    prediction = _from_mixture(result)
    prediction["trace"] = _json(result)
    prediction["name_log_potentials"] = _json(logs)
    prediction["source"] = source
    prediction["factor_mode"] = mode.name
    elapsed = time.perf_counter() - start
    if common["seconds"] + elapsed >= limits["wall_seconds_per_question"]:
        return _failed("QUESTION_TIME_LIMIT")
    return prediction


def propose(raw, temperature=1.0):
    """Text-predictor output only: no row, target, accepted answer or gold input."""
    if not raw["complete"]:
        return {"A": _failed("ENCODER_INCOMPLETE"), "B": _failed("ENCODER_INCOMPLETE"),
                "common": {"complete": False}}
    start = time.perf_counter()
    old = execute_heads(tuple(raw["labels"]), tuple(raw["names"]), raw["heads"], temperature)
    common = {"complete": old["mixture"]["complete"], "world": old["world"],
              "focus": old["focus"], "candidates": old["candidates"],
              "seconds": raw["seconds"] + time.perf_counter() - start}
    a = dict(old["mixture"], names=raw["names"], trace=old["traces"]["mixture"]
             if "mixture" in old["traces"] else None)
    if common["seconds"] >= INFERENCE_LIMITS["wall_seconds_per_question"]:
        common["complete"] = False
        a = _failed("QUESTION_TIME_LIMIT")
    try:
        logs = [[math.log(p) for p in _softmax(row, 1.0)] for row in raw["heads"]["name"]]
        b = _integrate(common, logs, "r3b.predicted_name_distribution", FactorMode.PROBABILISTIC)
    except _ExecutionFailure as error:
        b = _failed(str(error))
    return {"A": dict(a, names=raw["names"]), "B": dict(b, names=raw["names"]),
            "common": common}


def diagnose_gold_names(common, name_indices):
    """C only: gold name indices, NEVER corrected relations/focus/query weights.

    The caller must persist A/B before invoking this diagnostic. This is not an
    answer oracle upper bound: other errors remain, and errors can cancel.
    """
    if (type(name_indices) is not list or len(name_indices) != 6
            or any(type(i) is not int or i not in (0, 1) for i in name_indices)):
        raise ValueError("C requires exactly six binary name indices")
    logs = [[0.0 if a == i else -math.inf for a in range(2)] for i in name_indices]
    return _integrate(common, logs, "r3b.GOLD_NAME_DIAGNOSTIC_ONLY", FactorMode.DEDUCTIVE)
