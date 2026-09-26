"""Independent single-factor marginal for the exact candidates saved by R3-G."""

from dataclasses import fields, is_dataclass
from enum import Enum
from fractions import Fraction
from hashlib import sha256
import math
import time

from ..core import (
    FactorGraph, FactorId, FactorMode, FactorOrigin, NumericalInferenceError,
    SourceId, SortId, StateSpaceTooLarge, SymbolId, TableFactor,
    ValueQuery, ValueVar, VarId, infer_exact,
)
from ..r3g.route import enumerate_targets, validate_world_query

MAX_ASSIGNMENTS = 1_000
MAX_FACTOR_CELLS = 1_000


def _json(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if is_dataclass(value):
        return {field.name: _json(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    if type(value) is float and not math.isfinite(value):
        return "-Infinity" if value < 0 else "Infinity"
    return value


def validate_g_prediction(record: dict, prediction: dict) -> tuple[tuple[str, ...], dict[str, str]]:
    """Authenticate the G candidate inventory against its structured input only."""
    ids, edges, names_by_id, _ = validate_world_query(record["world"], record["query"])
    expected = enumerate_targets(ids, edges, record["query"])
    expected_targets = [{"entity_id": ref, "witness_paths": [list(path) for path in paths]}
                        for ref, paths in expected]
    expected_prediction_fields = {
        "row_id", "split", "targets", "candidate_count", "candidate_names",
        "status", "required_cells", "unresolved_mass", "domain", "masses",
        "route", "answer", "candidates",
    }
    if (type(prediction) is not dict or set(prediction) != expected_prediction_fields
            or prediction.get("row_id") != record["row_id"]):
        raise ValueError("R3-G prediction identity mismatch")
    if (prediction.get("split") != record["split"] or prediction.get("targets") != expected_targets
            or prediction.get("status") != "EVALUATED"):
        raise ValueError("R3-G saved target inventory differs from structured query")
    refs = tuple(ref for ref, _ in expected)
    if type(prediction.get("candidate_count")) is not int or prediction["candidate_count"] != len(refs):
        raise ValueError("R3-G candidate count differs from target inventory")
    expected_names = [[ref, names_by_id[ref]] for ref in refs]
    if prediction.get("candidate_names") != expected_names:
        raise ValueError("R3-G candidate names differ from runtime world")
    candidates = prediction.get("candidates")
    if type(candidates) is not list or len(candidates) != len(refs):
        raise ValueError("R3-G candidate result count mismatch")
    by_id = {item.get("candidate_id"): item for item in candidates if type(item) is dict}
    if len(by_id) != len(refs):
        raise ValueError("R3-G candidate IDs are missing or duplicated")
    expected_masses = {name: Fraction(0, 1) for name in record["world"]["name_domain"]}
    for ref in refs:
        candidate_id = "target-" + sha256(ref.encode("utf-8")).hexdigest()[:16]
        candidate = by_id.get(candidate_id)
        trace = None if candidate is None else candidate.get("trace")
        if (candidate is None or set(candidate) != {
                    "candidate_id", "weight", "status", "support", "required_assignments",
                    "reason", "trace",
                }
                or candidate.get("weight") != [1, len(refs)]
                or candidate.get("status") != "OK" or type(trace) is not dict
                or candidate.get("support") != [names_by_id[ref]]
                or candidate.get("reason") is not None
                or type(candidate.get("required_assignments")) is not int
                or candidate["required_assignments"] <= 0):
            raise ValueError("R3-G candidate mixture is incomplete or not uniformly weighted")
        trace_fields = {
            "query", "resolved_variable_id", "posterior", "factor_uses", "contributions",
            "total_assignment_count", "feasible_assignment_count", "log_partition", "algorithm",
        }
        posterior = trace.get("posterior")
        if (set(trace) != trace_fields or trace.get("algorithm") != "exact_enumeration.v1"
                or type(trace.get("total_assignment_count")) is not int
                or trace["total_assignment_count"] != candidate["required_assignments"]
                or type(trace.get("feasible_assignment_count")) is not int
                or trace["feasible_assignment_count"] != 1
                or type(trace.get("log_partition")) not in (int, float)
                or not math.isfinite(trace["log_partition"])
                or abs(trace["log_partition"]) > 1e-12
                or type(posterior) is not dict
                or type(posterior.get("domain")) is not list
                or type(posterior.get("probabilities")) is not list
                or len(posterior["domain"]) != len(posterior["probabilities"])):
            raise ValueError("R3-G candidate trace is malformed")
        posterior_domain = [item.get("value") for item in posterior["domain"] if type(item) is dict]
        probabilities = posterior["probabilities"]
        if (len(posterior_domain) != len(posterior["domain"])
                or set(posterior_domain) != set(record["world"]["name_domain"])
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                       for value in probabilities)
                or abs(math.fsum(probabilities) - 1.0) > 1e-12):
            raise ValueError("R3-G candidate trace posterior domain/mass is malformed")
        trace_support = [name for name, probability in zip(posterior_domain, probabilities)
                         if probability > 0.0]
        if trace_support != [names_by_id[ref]]:
            raise ValueError("R3-G candidate trace does not support its declared answer")
        expected_masses[names_by_id[ref]] += Fraction(1, len(refs))
    if prediction.get("unresolved_mass") != [0, 1]:
        raise ValueError("R3-G candidate mixture contains unresolved mass")
    domain = prediction.get("domain")
    masses = prediction.get("masses")
    if (type(domain) is not list or tuple(domain) != tuple(sorted(record["world"]["name_domain"]))
            or type(masses) is not list or len(masses) != len(domain)
            or any(type(value) is not float or not math.isfinite(value) or value < 0 for value in masses)
            or abs(math.fsum(masses) - 1.0) > 1e-12):
        raise ValueError("R3-G answer marginal is malformed")
    expected_domain = tuple(sorted(record["world"]["name_domain"]))
    if tuple(domain) != expected_domain:
        raise ValueError("R3-G answer marginal domain is not canonical")
    expected_mass_vector = tuple(float(expected_masses[name]) for name in expected_domain)
    if any(abs(actual - expected) > 1e-12 for actual, expected in zip(masses, expected_mass_vector)):
        raise ValueError("R3-G answer marginal does not equal its candidate-wise mixture")
    expected_support = tuple(sorted({names_by_id[ref] for ref in refs}))
    actual_support = tuple(name for name, mass in zip(domain, masses) if mass > 0.0)
    expected_route = "CLARIFY" if len(expected_support) > 1 else "ANSWER"
    expected_answer = expected_support[0] if expected_route == "ANSWER" else None
    if (actual_support != expected_support or prediction.get("route") != expected_route
            or prediction.get("answer") != expected_answer):
        raise ValueError("R3-G answer support/route differs from its candidate inventory")
    return refs, names_by_id


def build_joint_factor_prediction(record: dict, g_prediction: dict) -> dict:
    """Marginalize one (referent,name) factor, without R1 compiler/mixture helpers."""
    total_started = time.perf_counter()
    refs, names_by_id = validate_g_prediction(record, g_prediction)
    name_domain = tuple(sorted(record["world"]["name_domain"]))
    ref_var = ValueVar(VarId("r3h.referent"), SortId("r3h.entity"),
                       tuple(SymbolId("ref." + ref) for ref in refs))
    name_var = ValueVar(VarId("r3h.name"), SortId("r3h.name"),
                        tuple(SymbolId(name) for name in name_domain))
    table = tuple(0.0 if names_by_id[ref] == name else -math.inf
                  for ref in refs for name in name_domain)
    if len(table) > MAX_FACTOR_CELLS:
        return {"row_id": record["row_id"], "split": record["split"],
                "complete": False, "reason": "FACTOR_CELL_LIMIT",
                "refs": list(refs), "names": [], "probabilities": {}, "route": "INCOMPLETE",
                "answer": None, "needs_clarification": False, "unresolved_mass": None,
                "trace": None, "feasible_assignment_count": None, "total_assignment_count": None,
                "log_partition": None, "required_factor_cells": len(table),
                "max_factor_cells": MAX_FACTOR_CELLS, "elapsed_seconds": 0.0,
                "total_elapsed_seconds": time.perf_counter() - total_started}

    digest = sha256(record["row_id"].encode("utf-8")).hexdigest()
    factor = TableFactor(
        FactorId("r3h.joint." + digest[:20]), (ref_var.id, name_var.id), table,
        FactorOrigin(SourceId("r3h.oracle." + digest[:20]), FactorMode.DEDUCTIVE,
                    "r3h.joint." + digest[:20]),
    )
    graph = FactorGraph((ref_var, name_var), (factor,))
    inference_started = time.perf_counter()
    try:
        result = infer_exact(graph, ValueQuery(name_var), max_assignments=MAX_ASSIGNMENTS)
    except (NumericalInferenceError, StateSpaceTooLarge) as error:
        # A solver budget/numerical failure is incomplete, never a semantic mismatch.
        inference_elapsed = time.perf_counter() - inference_started
        return {"row_id": record["row_id"], "split": record["split"],
                "complete": False, "reason": type(error).__name__ + ": " + str(error),
                "refs": list(refs), "names": [], "probabilities": {}, "route": "INCOMPLETE",
                "answer": None, "needs_clarification": False, "unresolved_mass": None,
                "trace": None, "feasible_assignment_count": None, "total_assignment_count": None,
                "log_partition": None,
                "required_factor_cells": len(table), "max_factor_cells": MAX_FACTOR_CELLS,
                "elapsed_seconds": inference_elapsed,
                "total_elapsed_seconds": time.perf_counter() - total_started}
    inference_elapsed = time.perf_counter() - inference_started
    support = [item.value.value for item in result.trace.contributions
               if item.feasible_assignment_count > 0]
    probabilities = {value.value: probability
                     for value, probability in zip(result.posterior.domain, result.posterior.probabilities)}
    route = "ANSWER" if len(support) == 1 else "CLARIFY" if len(support) > 1 else "INCONSISTENT"
    return {
        "row_id": record["row_id"], "split": record["split"], "complete": True,
        "refs": list(refs), "names": support, "probabilities": probabilities,
        "route": route, "answer": support[0] if route == "ANSWER" else None,
        "needs_clarification": route == "CLARIFY", "unresolved_mass": [0, 1],
        "feasible_assignment_count": result.trace.feasible_assignment_count,
        "total_assignment_count": result.trace.total_assignment_count,
        "log_partition": result.trace.log_partition,
        "required_factor_cells": len(table), "max_factor_cells": MAX_FACTOR_CELLS,
        "trace": _json(result.trace), "elapsed_seconds": inference_elapsed,
        "total_elapsed_seconds": time.perf_counter() - total_started,
    }


__all__ = ["build_joint_factor_prediction", "validate_g_prediction"]
