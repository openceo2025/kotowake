"""Execute learned head logits through a bounded, conditional meaning space.

No text parsing, gold lookup, world-reference import, or learning occurs here.
The fixed world is decoded, not established as true or probabilistically complete.
Only anchor/hops alternatives conditional on that world/focus are integrated.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from fractions import Fraction
import math
import time

from ..connection.mixture import AnswerBatch, Interpretation, Route, evaluate_batch
from ..core import (
    FactorGraph, FactorId, FactorMode, FactorOrigin, NumericalInferenceError,
    SortId, SourceId, SymbolId, TableFactor, ValueQuery, ValueVar, VarId,
)
from ..research_data.experiment import SPEC


INFERENCE_LIMITS = dict(SPEC["inference"])
_HEAD_SHAPES = {"name": (6, 2), "edge": (6, 6), "anchor": (6,),
                "focus": (7,), "hops": (4,), "direct": (2,)}


class _ExecutionFailure(Exception):
    """An anticipated numerical or resource failure, not a programming error."""


def _inventory(values, length, label):
    if type(values) is not tuple or len(values) != length:
        raise TypeError(f"{label} must be a tuple of {length} strings")
    if any(type(value) is not str for value in values):
        raise TypeError(f"{label} must contain strings")
    if any(not value for value in values) or len(set(values)) != length:
        raise ValueError(f"{label} must be nonempty and unique")


def _shape(values, shape, label):
    if type(values) is not list or len(values) != shape[0]:
        raise TypeError(f"{label} has the wrong list shape")
    if len(shape) == 1:
        if any(type(value) is not float for value in values):
            raise TypeError(f"{label} must contain built-in float logits")
    else:
        for index, row in enumerate(values):
            _shape(row, shape[1:], f"{label}[{index}]")


def _flatten(values):
    for value in values:
        if isinstance(value, list):
            yield from _flatten(value)
        else:
            yield value


def _softmax(logits, temperature):
    if not logits or any(not math.isfinite(value) for value in logits):
        raise _ExecutionFailure("NONFINITE_LOGITS")
    maximum = max(logits)
    scaled = [(value - maximum) / temperature for value in logits]
    if any(not math.isfinite(value) for value in scaled):
        raise _ExecutionFailure("SOFTMAX_RANGE_FAILURE")
    numerators = [math.exp(value) for value in scaled]
    if any(value == 0.0 for value in numerators):
        raise _ExecutionFailure("SOFTMAX_POSITIVE_MASS_UNDERFLOW")
    total = math.fsum(numerators)
    probabilities = [value / total for value in numerators]
    if any(value <= 0.0 or not math.isfinite(value) for value in probabilities):
        raise _ExecutionFailure("SOFTMAX_POSITIVE_MASS_UNDERFLOW")
    return probabilities


def _fraction_weights(probabilities):
    # Correct floating summation drift across ALL candidates, never survivors.
    exact = [Fraction.from_float(value) for value in probabilities]
    total = sum(exact, Fraction(0))
    weights = [value / total for value in exact]
    if any(float(value) == 0.0 for value in weights):
        raise _ExecutionFailure("WEIGHT_POSITIVE_MASS_UNDERFLOW")
    return weights


def _argmax(values):
    return max(range(len(values)), key=lambda index: values[index])


def _path_exists(edges, source, target):
    pending = [source]
    visited = set()
    while pending:
        current = pending.pop()
        if current == target:
            return True
        if current not in visited:
            visited.add(current)
            pending.extend(b for a, b in edges if a == current)
    return False


def _decode_edges(scores):
    choices = sorted(((a, b) for a in range(6) for b in range(6) if a != b),
                     key=lambda edge: (-scores[edge[0]][edge[1]], edge[0], edge[1]))
    selected = []
    for owner, owned in choices:
        if not _path_exists(selected, owned, owner):
            selected.append((owner, owned))
            if len(selected) == 5:
                return selected
    raise _ExecutionFailure("DAG_DECODE_FAILED")


def _frontiers(edges, anchor, hops):
    frontier = {anchor}
    history = [sorted(frontier)]
    for _ in range(hops):
        frontier = {owned for owner, owned in edges if owner in frontier}
        history.append(sorted(frontier))
    return history


def _compile(candidate, name_indices, weight):
    referent = ValueVar(VarId("referent"), SortId("entity"),
                        tuple(SymbolId(f"entity.{index}") for index in range(6)))
    answer = ValueVar(VarId("answer_name"), SortId("name"),
                      (SymbolId("name.0"), SymbolId("name.1")))
    allowed = set(candidate["refs"])
    logs = tuple(0.0 if ref in allowed and name_indices[ref] == name else -math.inf
                 for ref in range(6) for name in range(2))
    identifier = f"a{candidate['anchor']}.h{candidate['hops']}"
    factor = TableFactor(FactorId("r3." + identifier), (referent.id, answer.id), logs,
                         FactorOrigin(SourceId("r3.predicted_world"), FactorMode.DEDUCTIVE,
                                      "r3." + identifier))
    return Interpretation(identifier, FactorGraph((referent, answer), (factor,)),
                          ValueQuery(answer), weight)


def _json(value):
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, Enum):
        return value.name
    if is_dataclass(value):
        return {field.name: _json(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _failed(reason):
    return {"probabilities": [0.0, 0.0], "complete": False,
            "raw_route": "INCOMPLETE", "unresolved_mass": 1.0, "reason": reason}


def _from_mixture(result):
    by_name = {symbol.value: probability for symbol, probability in zip(result.domain, result.masses)}
    return {"probabilities": [by_name["name.0"], by_name["name.1"]],
            "complete": result.search_complete and result.unresolved_mass == 0,
            "raw_route": result.route.name, "unresolved_mass": float(result.unresolved_mass)}


def _invalidate_structured(report, reason):
    """Preserve actual R1 traces while sharing a structural execution failure."""
    for arm in ("top1", "mixture"):
        previous = report[arm]
        if previous["complete"]:
            report["traces"].setdefault("discarded_completed_outputs", {})[arm] = previous
            report[arm] = _failed(reason)
            report[arm]["raw_route"] = previous["raw_route"]
        else:
            # Partial R1 masses stay partial; never rescale them to total one.
            report[arm]["reason"] = reason
    report["traces"]["structural_failure"] = reason


def execute_heads(labels: tuple[str, ...], names: tuple[str, ...], heads: dict,
                  temperature: float = 1.0) -> dict:
    """Return raw probabilities and traces, before calibrated action thresholds.

Shape/type violations raise. Finite-precision and fixed execution-budget failures
produce incomplete outcomes. The caller must additionally include text encoding
and neural forward time when enforcing R2's end-to-end per-question limit.
"""
    started = time.perf_counter()
    _inventory(labels, 6, "labels")
    _inventory(names, 2, "names")
    if type(heads) is not dict or set(heads) != set(_HEAD_SHAPES):
        raise TypeError("heads must contain exactly name/edge/anchor/focus/hops/direct")
    for key, shape in _HEAD_SHAPES.items():
        _shape(heads[key], shape, key)
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive, not bool")
    temperature = float(temperature)
    limits = dict(INFERENCE_LIMITS)
    for key in ("max_candidates", "assignments_per_candidate", "assignments_total"):
        if type(limits[key]) is not int or limits[key] <= 0:
            raise ValueError("inference limits must be positive integers")
    wall_limit = limits["wall_seconds_per_question"]
    if type(wall_limit) not in (int, float) or not math.isfinite(wall_limit) or wall_limit <= 0:
        raise ValueError("wall limit must be finite and positive")

    def deadline():
        if time.perf_counter() - started >= wall_limit:
            raise _ExecutionFailure("QUESTION_TIME_LIMIT")

    report = {"direct": _failed("NOT_EXECUTED"), "top1": _failed("NOT_EXECUTED"),
              "mixture": _failed("NOT_EXECUTED"), "world": None, "focus": None,
              "candidates": [], "traces": {
                  "schema": "r3-execution.1", "conditional_on_decoded_world_and_focus": True,
                  "temperature": temperature, "world_confidence": None,
                  "elapsed_seconds": {}, "limits": limits}}
    direct_started = time.perf_counter()
    try:
        probabilities = _softmax(heads["direct"], temperature)
        deadline()
        report["direct"] = {"probabilities": probabilities, "complete": True,
                            "raw_route": "DIRECT_SOFTMAX", "unresolved_mass": 0.0}
    except _ExecutionFailure as error:
        report["direct"] = _failed(str(error))
    report["traces"]["elapsed_seconds"]["direct"] = time.perf_counter() - direct_started

    try:
        deadline()
        if any(not math.isfinite(value) for key in _HEAD_SHAPES if key != "direct"
               for value in _flatten(heads[key])):
            raise _ExecutionFailure("NONFINITE_STRUCTURAL_LOGITS")
        name_indices = [_argmax(row) for row in heads["name"]]
        edges = _decode_edges(heads["edge"])
        chosen_focus = _argmax(heads["focus"])
        focus = None if chosen_focus == 0 else chosen_focus - 1
        report["world"] = {"labels": list(labels), "names": list(names),
                           "name_indices": name_indices, "edges": [list(edge) for edge in edges]}
        report["focus"] = focus
        candidates, logits = [], []
        for anchor in range(6):
            for hops in range(4):
                deadline()
                frontiers = _frontiers(edges, anchor, hops)
                refs = frontiers[-1] if focus is None else [ref for ref in frontiers[-1] if ref == focus]
                if not refs:
                    continue  # Grammar mask, before probability normalization.
                candidate = {"anchor": anchor, "hops": hops, "refs": list(refs),
                             "frontiers": frontiers, "weight": None}
                candidates.append(candidate)
                try:
                    logits.append(math.fsum((heads["anchor"][anchor], heads["hops"][hops])))
                except OverflowError as error:
                    raise _ExecutionFailure("JOINT_LOGIT_OVERFLOW") from error
        report["candidates"] = candidates
        if not candidates or len(candidates) > limits["max_candidates"]:
            raise _ExecutionFailure("CANDIDATE_LIMIT")
        if 12 > limits["assignments_per_candidate"] or 12 * len(candidates) > limits["assignments_total"]:
            raise _ExecutionFailure("ASSIGNMENT_LIMIT")
        weights = _fraction_weights(_softmax(logits, temperature))
        interpretations = []
        for candidate, weight in zip(candidates, weights):
            deadline()
            candidate["weight"] = float(weight)
            candidate["weight_fraction"] = [weight.numerator, weight.denominator]
            interpretations.append(_compile(candidate, name_indices, weight))
        report["traces"]["conditional_search_complete"] = True
        report["traces"]["factors"] = [
            {"candidate_id": item.candidate_id, "query": _json(item.query), "graph": _json(item.graph),
             "frontiers": candidate["frontiers"], "refs": candidate["refs"]}
            for item, candidate in zip(interpretations, candidates)
        ]
        top_index = _argmax(logits)
        top = interpretations[top_index]
        report["traces"]["top1_candidate_id"] = top.candidate_id
        deadline()
        arm_started = time.perf_counter()
        top_result = evaluate_batch(AnswerBatch("r3.name", (
            Interpretation(top.candidate_id, top.graph, top.query, Fraction(1)),), True),
            max_assignments=limits["assignments_per_candidate"], max_total_assignments=limits["assignments_total"])
        report["traces"]["elapsed_seconds"]["top1"] = time.perf_counter() - arm_started
        report["top1"] = _from_mixture(top_result)
        report["traces"]["top1"] = _json(top_result)
        deadline()
        arm_started = time.perf_counter()
        mixed = evaluate_batch(AnswerBatch("r3.name", tuple(interpretations), True),
                               max_assignments=limits["assignments_per_candidate"],
                               max_total_assignments=limits["assignments_total"])
        report["traces"]["elapsed_seconds"]["mixture"] = time.perf_counter() - arm_started
        report["mixture"] = _from_mixture(mixed)
        report["traces"]["mixture"] = _json(mixed)
        deadline()
        if not report["top1"]["complete"] or not report["mixture"]["complete"]:
            _invalidate_structured(report, "CANDIDATE_INFERENCE_FAILURE")
    except (_ExecutionFailure, NumericalInferenceError) as error:
        _invalidate_structured(report, str(error))
    report["traces"]["elapsed_seconds"]["execution_total"] = time.perf_counter() - started
    return report


__all__ = ["execute_heads"]
