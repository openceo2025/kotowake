"""One-shot three-route oracle comparison over authenticated R3-G inputs."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import traceback

from ..research_data.seal import write_new
from ..r3g import auth
from ..r3g.run import _canonical, _jsonl, _sha, _code_hashes as _g_code_hashes
from .route import build_joint_factor_prediction, validate_g_prediction


class HNotNeededError(RuntimeError):
    """The preregistered singleton stop condition says not to run H."""


PRIOR_FULL_ORACLE_COMPARISON_EXISTS = False
PRIOR_COMPARISON_AUDIT = (
    "Independent read-only review (2026-09-27): R1 tests verify the compiler "
    "and candidate mixtures separately; R3B tests a learned per-candidate "
    "joint factor. No existing test compares the same authenticated R2 oracle "
    "rows across WORLD_REFERENCE, one full-set M1 joint factor, and the R1 "
    "candidate mixture. See test_r1_semantic_compiler.py, "
    "test_r1_answer_mixture.py, and test_r3b_engine.py."
)


def _code_hashes(root: Path) -> dict[str, str]:
    fixed = ("src/kotowake/v3/r3h/__init__.py", "src/kotowake/v3/r3h/route.py",
             "src/kotowake/v3/r3h/run.py", "scripts/r3h_run.py",
             "src/kotowake/v3/research_data/seal.py",
             "src/kotowake/v3/research_data/world_reference.py")
    tree_paths = []
    for relative in ("src/kotowake/v3/core", "src/kotowake/v3/connection"):
        tree_paths.extend(path.relative_to(root).as_posix()
                          for path in (root / relative).rglob("*.py"))
    paths = sorted(set(fixed) | set(tree_paths))
    return {name: _sha((root / name).read_bytes()) for name in paths}


def _load_g_predictions(root: Path, records: list[dict], bundle_manifest: dict) -> tuple[list[dict], dict, dict]:
    run_dir = root / "data/v3/r3g/run-1"
    commitment = json.loads((run_dir / "prediction-commitment.json").read_bytes())
    pred_bytes = (run_dir / "predictions.jsonl").read_bytes()
    if (commitment.get("input_manifest_sha256") != auth.TRUSTED_R3G_MANIFEST_SHA256
            or commitment.get("input_sha256") != bundle_manifest["files"]["inputs.jsonl"]["sha256"]
            or commitment.get("predictions", {}).get("sha256") != _sha(pred_bytes)
            or commitment.get("predictions", {}).get("bytes") != len(pred_bytes)):
        raise ValueError("R3-G prediction commitment does not authenticate for H")
    if commitment.get("code_sha256") != _g_code_hashes(root):
        raise ValueError("R3-G runtime code changed after its measured run")
    predictions = [json.loads(line) for line in pred_bytes.splitlines()]
    if len(predictions) != len(records) or commitment["predictions"].get("rows") != len(records):
        raise ValueError("R3-G prediction row count differs from sealed inputs")
    if [row.get("row_id") for row in predictions] != [row["row_id"] for row in records]:
        raise ValueError("R3-G prediction order/identity differs from sealed inputs")
    if any(row.get("split") != record["split"] for row, record in zip(predictions, records)):
        raise ValueError("R3-G prediction split differs from sealed inputs")
    for record, prediction in zip(records, predictions):
        validate_g_prediction(record, prediction)
    return predictions, commitment, pred_bytes


def _load_g_result(root: Path, records: list[dict], prediction_bytes: bytes) -> tuple[dict, bytes]:
    """Require the completed, passing G measurement before consuming H's run ID."""
    result_path = root / "data/v3/r3g/run-1/result.json"
    result_bytes = result_path.read_bytes()
    result = json.loads(result_bytes)
    if (type(result) is not dict or result.get("status") != "PASS"
            or result.get("manifest_sha256") != auth.TRUSTED_R3G_MANIFEST_SHA256
            or result.get("prediction_sha256") != _sha(prediction_bytes)):
        raise ValueError("R3-G result does not authorize the preregistered R3-H route comparison")
    singleton_check = result.get("r3h_singleton_stop_check", {}).get("all_candidate_sets_singleton")
    if type(singleton_check) is not bool:
        raise ValueError("R3-G singleton stop result is missing or malformed")
    row_seconds = result.get("row_seconds")
    if (type(row_seconds) is not list or len(row_seconds) != len(records)
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in row_seconds)):
        raise ValueError("R3-G per-row mixture timing is missing or malformed")
    return result, result_bytes


def _world_reference_record(record: dict) -> dict:
    from ..research_data.world_reference import evaluate_world
    reference = evaluate_world(record["world"], record["query"])
    supported_probabilities = {name: probability
                                for name, probability in zip(reference.names, reference.probabilities)}
    full_domain = tuple(sorted(record["world"]["name_domain"]))
    return {
        "refs": list(reference.refs), "names": list(reference.names),
        "probabilities": {name: float(supported_probabilities.get(name, 0)) for name in full_domain},
        "probabilities_fraction": {
            name: [supported_probabilities.get(name, 0).numerator,
                   supported_probabilities.get(name, 0).denominator or 1]
            for name in full_domain
        },
        "route": "CLARIFY" if reference.needs_clarification else "ANSWER",
        "answer": reference.names[0] if not reference.needs_clarification else None,
        "needs_clarification": reference.needs_clarification,
    }


def _build_prediction(record: dict, g_prediction: dict) -> dict:
    started = time.perf_counter()
    world_reference = _world_reference_record(record)
    reference_seconds = time.perf_counter() - started
    joint = build_joint_factor_prediction(record, g_prediction)
    candidate_details = []
    for candidate in g_prediction["candidates"]:
        trace = candidate["trace"]
        inference_trace = trace
        candidate_details.append({
            "candidate_id": candidate["candidate_id"],
            "weight": candidate["weight"], "status": candidate["status"],
            "support": candidate["support"],
            "required_assignments": candidate["required_assignments"],
            "feasible_assignment_count": inference_trace["feasible_assignment_count"],
            "total_assignment_count": inference_trace["total_assignment_count"],
            "log_partition": inference_trace["log_partition"],
            "trace_sha256": _sha(json.dumps(trace, ensure_ascii=False, sort_keys=True,
                                             separators=(",", ":"), allow_nan=False).encode("utf-8")),
        })
    mixture = {
        "refs": sorted(item["entity_id"] for item in g_prediction["targets"]),
        "names": sorted({name for _, name in g_prediction["candidate_names"]}),
        "probabilities": dict(zip(g_prediction["domain"], g_prediction["masses"])),
        "route": g_prediction["route"], "answer": g_prediction["answer"],
        "unresolved_mass": g_prediction["unresolved_mass"],
        "candidate_weights": sorted(candidate["weight"] for candidate in g_prediction["candidates"]),
        "candidate_count": g_prediction["candidate_count"],
        "trace_count": sum(candidate["trace"] is not None for candidate in g_prediction["candidates"]),
        "candidate_details": candidate_details,
    }
    return {"row_id": record["row_id"], "split": record["split"],
            "world_reference": world_reference, "joint_factor": joint,
            "r1_candidate_mixture": mixture,
            "reference_elapsed_seconds": reference_seconds}


def score_predictions(records: list[dict], predictions: list[dict], gold_rows: list[dict]) -> dict:
    if len(records) != len(predictions) or len(records) != len(gold_rows):
        raise ValueError("H input/prediction/gold row counts differ")
    ids = [row["row_id"] for row in records]
    if ids != [row.get("row_id") for row in predictions] or ids != [row.get("row_id") for row in gold_rows]:
        raise ValueError("H input/prediction/gold identities differ")

    details = []
    for record, prediction, gold_row in zip(records, predictions, gold_rows):
        reference = prediction["world_reference"]
        joint = prediction["joint_factor"]
        mixture = prediction["r1_candidate_mixture"]
        gold = gold_row["gold"]
        gold_prob = {name: numerator / denominator
                     for name, (numerator, denominator) in zip(gold["names"], gold["probabilities"])}
        for name in record["world"]["name_domain"]:
            gold_prob.setdefault(name, 0.0)
        joint_complete = joint.get("complete") is True
        routes = (reference["route"], joint.get("route"), mixture["route"])
        supports = (tuple(reference["names"]), tuple(joint.get("names", ())), tuple(mixture["names"]))
        ref_set = tuple(reference["refs"])
        mixture_ref_exact = tuple(mixture["refs"]) == ref_set
        gold_ref_exact = ref_set == tuple(sorted(gold["accepted_refs"]))
        joint_ref_exact = tuple(joint.get("refs", ())) == ref_set if joint_complete else None
        ref_exact = (joint_ref_exact and gold_ref_exact and mixture_ref_exact) if joint_complete else None
        mixture_support_exact = supports[0] == supports[2]
        joint_support_exact = supports[0] == supports[1] if joint_complete else None
        support_exact = (joint_support_exact and mixture_support_exact
                         and tuple(gold["names"]) == tuple(reference["names"])) if joint_complete else None
        ref_prob = reference["probabilities"]
        joint_prob = joint.get("probabilities", {})
        mixture_prob = mixture["probabilities"]
        max_joint_delta = (max((abs(joint_prob[name] - ref_prob[name]) for name in ref_prob), default=0.0)
                           if joint_complete else None)
        max_mixture_delta = max((abs(mixture_prob[name] - ref_prob[name]) for name in ref_prob), default=0.0)
        max_joint_gold_delta = (max((abs(joint_prob[name] - gold_prob[name]) for name in ref_prob), default=0.0)
                                if joint_complete else None)
        max_mixture_gold_delta = max((abs(mixture_prob[name] - gold_prob[name]) for name in ref_prob), default=0.0)
        route_exact = routes[0] == routes[1] == routes[2] if joint_complete else None
        clarify_exact = ((reference["needs_clarification"] == (joint["route"] == "CLARIFY")
                          == (mixture["route"] == "CLARIFY")
                          == gold["needs_clarification"]) if joint_complete else None)
        gold_exact = (tuple(gold["names"]) == tuple(reference["names"])
                      and tuple(sorted(gold["accepted_refs"])) == tuple(reference["refs"])
                      and gold["needs_clarification"] == reference["needs_clarification"])
        unresolved_ok = joint.get("unresolved_mass") == [0, 1]
        trace_gate = joint_complete and joint.get("trace") is not None
        tolerance = (max(max_joint_delta, max_mixture_delta,
                         max_joint_gold_delta, max_mixture_gold_delta) <= 1e-12
                     if joint_complete else None)
        passed = (all((ref_exact, support_exact, route_exact, clarify_exact,
                       gold_exact, unresolved_ok, trace_gate, tolerance,
                       mixture["unresolved_mass"] == [0, 1],
                       mixture["trace_count"] == mixture["candidate_count"]))
                  if joint_complete else None)
        details.append({
            "row_id": record["row_id"], "split": record["split"],
            "candidate_count": mixture["candidate_count"],
            "reference_count": len(ref_set), "reference_set_exact": ref_exact,
            "joint_reference_set_exact": joint_ref_exact,
            "mixture_reference_set_exact": mixture_ref_exact,
            "gold_reference_set_exact": gold_ref_exact,
            "support_exact": support_exact, "route_exact": route_exact,
            "joint_support_exact": joint_support_exact,
            "mixture_support_exact": mixture_support_exact,
            "clarification_exact": clarify_exact, "gold_exact": gold_exact,
            "joint_max_abs_delta_reference": max_joint_delta,
            "mixture_max_abs_delta_reference": max_mixture_delta,
            "joint_max_abs_delta_gold": max_joint_gold_delta,
            "mixture_max_abs_delta_gold": max_mixture_gold_delta,
            "probability_tolerance_pass": tolerance,
            "joint_complete": joint_complete, "incomplete": not joint_complete,
            "incomplete_reason": joint.get("reason"),
            "joint_unresolved_mass": joint.get("unresolved_mass"),
            "joint_trace_gate": trace_gate,
            "joint_feasible_assignments": joint.get("feasible_assignment_count"),
            "joint_total_assignments": joint.get("total_assignment_count"),
            "joint_log_partition": joint.get("log_partition"),
            "joint_table_cells": joint.get("required_factor_cells"),
            "joint_inference_seconds": joint.get("elapsed_seconds"),
            "joint_total_seconds": joint.get("total_elapsed_seconds"),
            "world_reference_seconds": prediction["reference_elapsed_seconds"],
            "r1_candidate_route_seconds": None,
            "route_values": {"world_reference": routes[0], "joint_factor": routes[1], "r1_candidate_mixture": routes[2]},
            "case": "SAME_NAME_MULTI_REF" if len(ref_set) > 1 and len(reference["names"]) == 1 else
                    "DIFFERENT_NAME_MULTI_REF" if len(ref_set) > 1 and len(reference["names"]) > 1 else
                    "SINGLE_REF" if len(ref_set) == 1 else "OTHER",
            "pass": passed,
        })

    splits = {}
    for split in ("train", "dev_tune"):
        rows = [row for row in details if row["split"] == split]
        if not rows:
            raise ValueError(f"R3-H result has no {split} rows")
        completed = [row for row in rows if row["pass"] is not None]
        joint_deltas = [row["joint_max_abs_delta_reference"] for row in completed]
        splits[split] = {
            "rows": len(rows), "passed": sum(row["pass"] is True for row in rows),
            "incomplete": sum(row["incomplete"] for row in rows),
            "all_pass": all(row["pass"] is True for row in rows),
            "same_name_multi_ref": sum(row["case"] == "SAME_NAME_MULTI_REF" for row in rows),
            "different_name_multi_ref": sum(row["case"] == "DIFFERENT_NAME_MULTI_REF" for row in rows),
            "same_name_answer_pass": sum(row["case"] == "SAME_NAME_MULTI_REF" and row["pass"] is True for row in rows),
            "different_name_clarify_pass": sum(row["case"] == "DIFFERENT_NAME_MULTI_REF" and row["pass"] is True for row in rows),
            "max_joint_abs_delta_reference": max(joint_deltas) if joint_deltas else None,
            "max_mixture_abs_delta_reference": max(row["mixture_max_abs_delta_reference"] for row in rows),
            "max_joint_table_cells": max(row["joint_table_cells"] or 0 for row in rows),
            "max_joint_inference_seconds": max(row["joint_inference_seconds"] or 0.0 for row in rows),
            "max_joint_total_seconds": max(row["joint_total_seconds"] or 0.0 for row in rows),
            "max_world_reference_seconds": max(row["world_reference_seconds"] for row in rows),
        }
    incomplete_total = sum(item["incomplete"] for item in splits.values())
    status = ("INCOMPLETE" if incomplete_total else
              "PASS" if all(item["all_pass"] for item in splits.values()) else "FAIL")
    return {"status": status,
            "splits": splits, "rows": details}


def run_once(root: Path) -> dict:
    root = Path(root).resolve()
    run_dir = root / "data/v3/r3h/run-1"
    if run_dir.exists():
        raise FileExistsError("R3-H run-1 already exists; one-shot runs cannot be reused")
    if auth.TRUSTED_R3G_MANIFEST_SHA256 == "UNPINNED":
        raise ValueError("R3-G bundle digest is not caller-pinned")
    records, bundle_manifest = auth.load_runtime_inputs(root)
    g_predictions, g_commitment, g_pred_bytes = _load_g_predictions(root, records, bundle_manifest)
    g_result, g_result_bytes = _load_g_result(root, records, g_pred_bytes)
    all_singleton = all(prediction["candidate_count"] == 1 for prediction in g_predictions)
    g_singleton_claim = g_result["r3h_singleton_stop_check"]["all_candidate_sets_singleton"]
    if g_singleton_claim is not all_singleton:
        raise ValueError("R3-G singleton stop result disagrees with authenticated candidate inventory")
    if all_singleton or PRIOR_FULL_ORACLE_COMPARISON_EXISTS:
        raise HNotNeededError("preregistered stop condition says R3-H is unnecessary")

    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    write_new(run_dir / "run-started.json", _canonical({
        "contract": "r3h-oracle-routes.2", "state": "STARTED", "started_at_utc": started,
        "input_manifest_sha256": auth.TRUSTED_R3G_MANIFEST_SHA256,
        "g_prediction_sha256": _sha(g_pred_bytes),
    }))
    try:
        predictions = [_build_prediction(record, g_prediction)
                       for record, g_prediction in zip(records, g_predictions)]
        prediction_bytes = _jsonl(predictions)
        write_new(run_dir / "predictions.jsonl", prediction_bytes)
        h_code_hashes = _code_hashes(root)
        prediction_identity = {"rows": len(predictions), "bytes": len(prediction_bytes),
                               "sha256": _sha(prediction_bytes)}
        write_new(run_dir / "prediction-commitment.json", _canonical({
            "input_manifest_sha256": auth.TRUSTED_R3G_MANIFEST_SHA256,
            "input_sha256": bundle_manifest["files"]["inputs.jsonl"]["sha256"],
            "g_prediction_sha256": _sha(g_pred_bytes),
            "predictions": prediction_identity,
            "code_sha256": h_code_hashes,
        }))

        # H gold is opened only after every three-route prediction is committed.
        gold_rows, _ = auth.load_scorer_gold(root)
        score = score_predictions(records, predictions, gold_rows)
        g_row_seconds = g_result.get("row_seconds")
        if type(g_row_seconds) is not list or len(g_row_seconds) != len(score["rows"]):
            raise ValueError("R3-G per-row mixture timing is missing or misaligned")
        for row, seconds in zip(score["rows"], g_row_seconds):
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError("R3-G per-row mixture time is invalid")
            row["r1_candidate_route_seconds"] = float(seconds)
        for split, summary in score["splits"].items():
            rows_for_split = [row for row in score["rows"] if row["split"] == split]
            summary["max_r1_candidate_route_seconds"] = max(
                row["r1_candidate_route_seconds"] for row in rows_for_split)
        input_bytes = (root / "data/v3/r3g/corpus-1/inputs.jsonl").read_bytes()
        gold_bytes = (root / "data/v3/r3g/corpus-1/gold.jsonl").read_bytes()
        report = {
            "schema": "r3h-run-result.1", "contract": "r3h-oracle-routes.2",
            "status": score["status"], "started_at_utc": started,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": auth.TRUSTED_R3G_MANIFEST_SHA256,
            "input_sha256": _sha(input_bytes), "gold_sha256": _sha(gold_bytes),
            "g_prediction_sha256": _sha(g_pred_bytes),
            "g_result_sha256": _sha(g_result_bytes),
            "prediction_sha256": prediction_identity["sha256"],
            "r3g_code_sha256": g_commitment["code_sha256"],
            "r3h_code_sha256": h_code_hashes,
            "prior_comparison_audit": PRIOR_COMPARISON_AUDIT,
            "split_summary": score["splits"], "rows": score["rows"],
            "scope_note": "Finite structured-oracle arithmetic cross-check only; no Japanese parsing, learning, calibration, or model-advantage evidence.",
        }
        write_new(run_dir / "result.json", _canonical(report))
        return report
    except BaseException as error:
        failure = {
            "schema": "r3h-run-failure.1", "started_at_utc": started,
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc(),
            "retry_policy": "Do not reuse run-1; investigate under a new preregistered run version.",
        }
        try:
            write_new(run_dir / "failure.json", _canonical(failure))
        finally:
            raise


__all__ = ["HNotNeededError", "run_once", "score_predictions"]
