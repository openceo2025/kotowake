"""One-shot, prediction-first execution and scorer-only comparison for R3-G."""

from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import time
import traceback

from ..research_data.seal import write_new
from . import auth
from .route import evaluate_record


def _canonical(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join(_canonical(row) for row in rows)


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _fraction_pairs(pairs: list[list[int]]) -> tuple[Fraction, ...]:
    return tuple(Fraction(numerator, denominator) for numerator, denominator in pairs)


def _check_row(prediction: dict, record: dict, reference, gold: dict) -> dict:
    predicted_refs = tuple(sorted(item["entity_id"] for item in prediction["targets"]))
    candidate_names = {entity_id: name for entity_id, name in prediction["candidate_names"]}
    target_names = tuple(sorted({candidate_names[ref] for ref in predicted_refs}))
    target_set_match = predicted_refs == reference.refs == tuple(sorted(gold["accepted_refs"]))
    name_match = target_names == reference.names == tuple(gold["names"])

    domain = prediction["domain"]
    masses = prediction["masses"]
    if len(domain) != len(masses) or len(set(domain)) != len(domain):
        raise ValueError("prediction answer domain/mass shape mismatch")
    mass_by_name = dict(zip(domain, masses))
    if set(mass_by_name) != set(record["world"]["name_domain"]):
        raise ValueError("prediction answer domain differs from registered name domain")
    support = tuple(sorted(name for name, mass in mass_by_name.items() if mass > 0.0))
    if support != reference.names:
        raise ValueError("R1 support differs from independent world reference")

    reference_prob = dict(zip(reference.names, reference.probabilities))
    gold_prob = dict(zip(gold["names"], _fraction_pairs(gold["probabilities"])))
    if set(gold_prob) != set(reference_prob):
        raise ValueError("R2 gold probability support differs from independent reference")
    max_reference_delta = max((abs(mass_by_name[name] - float(reference_prob[name]))
                               for name in reference.names), default=0.0)
    max_gold_delta = max((abs(mass_by_name[name] - float(gold_prob[name]))
                          for name in reference.names), default=0.0)
    gold_reference_match = (
        tuple(sorted(gold["accepted_refs"])) == reference.refs
        and tuple(gold["names"]) == reference.names
        and _fraction_pairs(gold["probabilities"]) == reference.probabilities
        and gold["needs_clarification"] == reference.needs_clarification
    )
    expected_route = "CLARIFY" if reference.needs_clarification else "ANSWER"
    candidates = prediction["candidates"]
    candidate_gate = (
        len(candidates) == prediction["candidate_count"]
        and all(item["status"] == "OK" and item["trace"] is not None for item in candidates)
    )
    return {
        "row_id": record["row_id"],
        "split": record["split"],
        "candidate_count": prediction["candidate_count"],
        "reference_count": len(reference.refs),
        "target_set_match": target_set_match,
        "name_support_match": name_match and support == reference.names,
        "gold_matches_reference": gold_reference_match,
        "probability_max_abs_delta_reference": max_reference_delta,
        "probability_max_abs_delta_gold": max_gold_delta,
        "probability_tolerance_pass": max_reference_delta <= 1e-12 and max_gold_delta <= 1e-12,
        "route": prediction["route"],
        "route_match": prediction["route"] == expected_route,
        "clarification_match": (prediction["route"] == "CLARIFY") == reference.needs_clarification,
        "unresolved_mass": prediction["unresolved_mass"],
        "unresolved_mass_zero": prediction["unresolved_mass"] == [0, 1],
        "candidate_trace_gate": candidate_gate,
        "required_cells": prediction["required_cells"],
        "required_assignments": [item["required_assignments"] for item in candidates],
    }


def score_predictions(records: list[dict], predictions: list[dict], gold_rows: list[dict]) -> dict:
    # Import the independent oracle only on the scorer path, after predictions
    # have been persisted by run_once and scorer gold has been authenticated.
    from ..research_data.world_reference import evaluate_world

    if len(records) != len(predictions) or len(records) != len(gold_rows):
        raise ValueError("input/prediction/gold row counts differ")
    input_ids = [row["row_id"] for row in records]
    prediction_ids = [row.get("row_id") for row in predictions]
    gold_ids = [row.get("row_id") for row in gold_rows]
    if input_ids != prediction_ids or input_ids != gold_ids:
        raise ValueError("input/prediction/gold row order or identity differs")

    details = []
    for record, prediction, gold_row in zip(records, predictions, gold_rows):
        reference = evaluate_world(record["world"], record["query"])
        detail = _check_row(prediction, record, reference, gold_row["gold"])
        detail["pass"] = all((detail["target_set_match"], detail["name_support_match"],
                              detail["gold_matches_reference"], detail["probability_tolerance_pass"],
                              detail["route_match"], detail["clarification_match"],
                              detail["unresolved_mass_zero"], detail["candidate_trace_gate"]))
        details.append(detail)

    splits = {}
    for split in ("train", "dev_tune"):
        rows = [row for row in details if row["split"] == split]
        if not rows:
            raise ValueError(f"R3-G result has no {split} rows")
        splits[split] = {
            "rows": len(rows),
            "passed": sum(row["pass"] for row in rows),
            "all_pass": all(row["pass"] for row in rows),
            "max_probability_abs_delta_reference": max(row["probability_max_abs_delta_reference"] for row in rows),
            "max_probability_abs_delta_gold": max(row["probability_max_abs_delta_gold"] for row in rows),
            "candidate_count_histogram": {
                str(count): sum(row["candidate_count"] == count for row in rows)
                for count in sorted({row["candidate_count"] for row in rows})
            },
        }
    return {"status": "PASS" if all(value["all_pass"] for value in splits.values()) else "FAIL",
            "splits": splits, "rows": details}


def _code_hashes(root: Path) -> dict[str, str]:
    fixed = (
        "src/kotowake/v3/r3g/auth.py",
        "src/kotowake/v3/r3g/route.py",
        "src/kotowake/v3/r3g/run.py",
        "scripts/r3g_prepare.py",
        "scripts/r3g_run.py",
        "src/kotowake/v3/research_data/seal.py",
        "src/kotowake/v3/research_data/world_reference.py",
    )
    tree_paths = []
    for relative in ("src/kotowake/v3/core", "src/kotowake/v3/connection"):
        tree_paths.extend(path.relative_to(root).as_posix()
                          for path in (root / relative).rglob("*.py"))
    paths = sorted(set(fixed) | set(tree_paths))
    return {name: _sha((root / name).read_bytes()) for name in paths}


def run_once(root: Path) -> dict:
    """Run exactly once. A started run directory is never reused or overwritten."""
    root = Path(root).resolve()
    run_dir = root / "data/v3/r3g/run-1"
    if auth.TRUSTED_R3G_MANIFEST_SHA256 == "UNPINNED":
        raise ValueError("R3-G caller-pinned bundle digest is not set")
    if run_dir.exists():
        raise FileExistsError("R3-G run-1 already exists; one-shot runs cannot be reused")
    # Preflight trust and input commitments before consuming the one-shot run ID.
    records, bundle_manifest = auth.load_runtime_inputs(root)
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    start_record = {
        "contract": auth.CONTRACT,
        "state": "STARTED",
        "started_at_utc": started,
        "trusted_manifest_sha256": auth.TRUSTED_R3G_MANIFEST_SHA256,
    }
    write_new(run_dir / "run-started.json", _canonical(start_record))
    try:
        predictions = []
        row_seconds = []
        for record in records:
            began = time.perf_counter()
            predictions.append(evaluate_record(record))
            row_seconds.append(time.perf_counter() - began)

        prediction_bytes = _jsonl(predictions)
        # Persist every model/runtime output and its commitment before opening gold.
        write_new(run_dir / "predictions.jsonl", prediction_bytes)
        prediction_identity = {"rows": len(predictions), "bytes": len(prediction_bytes),
                               "sha256": _sha(prediction_bytes)}
        code_hashes = _code_hashes(root)
        write_new(run_dir / "prediction-commitment.json", _canonical({
            "input_manifest_sha256": auth.TRUSTED_R3G_MANIFEST_SHA256,
            "input_sha256": bundle_manifest["files"]["inputs.jsonl"]["sha256"],
            "predictions": prediction_identity,
            "code_sha256": code_hashes,
        }))

        gold_rows, _ = auth.load_scorer_gold(root)
        score = score_predictions(records, predictions, gold_rows)
        gold_bytes = (root / "data/v3/r3g/corpus-1/gold.jsonl").read_bytes()
        input_bytes = (root / "data/v3/r3g/corpus-1/inputs.jsonl").read_bytes()
        report = {
            "schema": "r3g-run-result.1",
            "contract": auth.CONTRACT,
            "status": score["status"],
            "started_at_utc": started,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": auth.TRUSTED_R3G_MANIFEST_SHA256,
            "input_sha256": _sha(input_bytes),
            "gold_sha256": _sha(gold_bytes),
            "prediction_sha256": prediction_identity["sha256"],
            "code_sha256": code_hashes,
            "row_seconds": row_seconds,
            "split_summary": score["splits"],
            "rows": score["rows"],
            "r3h_singleton_stop_check": {
                "all_candidate_sets_singleton": all(row["candidate_count"] == 1 for row in score["rows"]),
                "decision": ("H_NOT_NEEDED_ALL_G_CANDIDATE_SETS_SINGLETON"
                             if all(row["candidate_count"] == 1 for row in score["rows"])
                             else "H_MAY_PROCEED_AFTER_APPLYING_OTHER_PREREGISTERED_STOP")
            },
            "scope_note": "Structured-world/query oracle diagnostic only; not Japanese parsing, learning, calibration, or generalization evidence.",
        }
        write_new(run_dir / "result.json", _canonical(report))
        return report
    except BaseException as error:
        failure = {
            "schema": "r3g-run-failure.1",
            "started_at_utc": started,
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "retry_policy": "Do not reuse run-1; investigate under a new preregistered run version.",
        }
        try:
            write_new(run_dir / "failure.json", _canonical(failure))
        finally:
            raise


__all__ = ["run_once", "score_predictions"]
