"""Offline contract tests for the R3-H three-route oracle comparison."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from kotowake.v3.r3g import auth as g_auth
from kotowake.v3.r3g.route import evaluate_record
from kotowake.v3.r3h import run as h_run
from kotowake.v3.r3h import route as h_route
from kotowake.v3.r3h.route import build_joint_factor_prediction, validate_g_prediction
from kotowake.v3.core import StateSpaceTooLarge
from kotowake.v3.research_data.world_reference import evaluate_world


def _record(row_id="row-1", split="train", *, same_name=False, focus=None):
    names = {"e0": "A", "e1": "B", "e2": "A", "e3": "A" if same_name else "B",
             "e4": "A", "e5": "B"}
    return {
        "row_id": row_id,
        "split": split,
        "world": {
            "entities": [{"id": entity_id, "label": "label-" + entity_id, "name": name}
                         for entity_id, name in names.items()],
            "edges": [["e0", "e1"], ["e1", "e2"], ["e1", "e3"], ["e2", "e4"], ["e3", "e5"]],
            "name_domain": ["A", "B"],
        },
        "query": {"anchor": "e0", "hops": 2, "focus": focus},
    }


def _gold_row(record):
    reference = evaluate_world(record["world"], record["query"])
    return {
        "row_id": record["row_id"],
        "gold": {
            "accepted_refs": list(reference.refs),
            "names": list(reference.names),
            "probabilities": [[value.numerator, value.denominator]
                              for value in reference.probabilities],
            "needs_clarification": reference.needs_clarification,
        },
    }


def _predictions(records):
    return [evaluate_record(record) for record in records]


def _h_predictions(records, g_predictions):
    return [h_run._build_prediction(record, g_prediction)
            for record, g_prediction in zip(records, g_predictions)]


@pytest.mark.parametrize(
    ("record", "expected_route", "expected_probabilities"),
    [
        (_record("same", "train", same_name=True), "ANSWER", {"A": 1.0, "B": 0.0}),
        (_record("different", "dev_tune"), "CLARIFY", {"A": 0.5, "B": 0.5}),
        (_record("single", "dev_tune", focus="e2"), "ANSWER", {"A": 1.0, "B": 0.0}),
    ],
)
def test_one_joint_factor_matches_independent_reference_and_r1_mixture(
    record, expected_route, expected_probabilities,
):
    g_prediction = evaluate_record(record)
    joint = build_joint_factor_prediction(record, g_prediction)
    reference = h_run._world_reference_record(record)

    assert joint["complete"] is True
    assert joint["refs"] == reference["refs"]
    assert joint["names"] == reference["names"]
    assert joint["probabilities"] == pytest.approx(expected_probabilities, abs=1e-12, rel=0)
    for name, probability in reference["probabilities"].items():
        assert joint["probabilities"][name] == pytest.approx(probability, abs=1e-12, rel=0)
    assert joint["route"] == reference["route"] == g_prediction["route"] == expected_route
    assert joint["answer"] == g_prediction["answer"] == reference["answer"]
    assert joint["unresolved_mass"] == [0, 1]
    assert joint["feasible_assignment_count"] == len(reference["refs"])
    assert joint["required_factor_cells"] == len(reference["refs"]) * len(record["world"]["name_domain"])
    assert joint["trace"] is not None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda row: row["targets"][0]["witness_paths"][0].__setitem__(0, "e5"),
        lambda row: row["candidate_names"][0].__setitem__(1, "B"),
        lambda row: row["candidates"][0].update(weight=[1, 1]),
        lambda row: row["candidates"][0].update(support=["B"]),
        lambda row: row["candidates"][0]["trace"]["posterior"]["probabilities"].__setitem__(0, 0.5),
        lambda row: row.update(domain=["B", "A"]),
        lambda row: row["masses"].__setitem__(0, 0.75),
        lambda row: row["masses"].__setitem__(1, 0.25),
        lambda row: row.update(split="dev_eval"),
        lambda row: row.update(status="INCOMPLETE"),
    ],
)
def test_g_candidate_inventory_and_marginal_are_authenticated(mutate):
    source = _record("tamper", same_name=True)
    prediction = deepcopy(evaluate_record(source))
    mutate(prediction)
    with pytest.raises(ValueError):
        validate_g_prediction(source, prediction)


def test_score_requires_all_three_routes_and_gold_to_match():
    records = [_record("same", "train", same_name=True), _record("different", "dev_tune")]
    g_predictions = _predictions(records)
    predictions = _h_predictions(records, g_predictions)
    gold_rows = [_gold_row(record) for record in records]

    result = h_run.score_predictions(records, predictions, gold_rows)
    assert result["status"] == "PASS"
    assert result["splits"]["train"]["same_name_answer_pass"] == 1
    assert result["splits"]["dev_tune"]["different_name_clarify_pass"] == 1
    assert all(row["pass"] for row in result["rows"])

    wrong_gold = deepcopy(gold_rows)
    wrong_gold[1]["gold"]["probabilities"] = [[1, 1], [0, 1]]
    failed = h_run.score_predictions(records, predictions, wrong_gold)
    assert failed["status"] == "FAIL"
    assert failed["rows"][1]["probability_tolerance_pass"] is False


def test_joint_solver_budget_exhaustion_is_incomplete_not_a_semantic_failure(monkeypatch):
    records = [_record("train", "train", same_name=True), _record("tune", "dev_tune")]
    g_predictions = _predictions(records)

    def stop_before_inference(*args, **kwargs):
        raise StateSpaceTooLarge(2_000, 1_000)

    monkeypatch.setattr(h_route, "infer_exact", stop_before_inference)
    predictions = _h_predictions(records, g_predictions)
    result = h_run.score_predictions(records, predictions, [_gold_row(record) for record in records])

    assert result["status"] == "INCOMPLETE"
    assert all(row["incomplete"] is True and row["pass"] is None for row in result["rows"])
    assert all(row["reference_set_exact"] is None and row["support_exact"] is None
               for row in result["rows"])
    assert all(row["incomplete_reason"].startswith("StateSpaceTooLarge:") for row in result["rows"])


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _prepare_runner(tmp_path, monkeypatch, records):
    g_predictions = _predictions(records)
    prediction_bytes = b"".join(_canonical(row) for row in g_predictions)
    manifest_sha = "a" * 64
    input_bytes = b"sealed runtime inputs\n"
    gold_bytes = b"scorer-only gold\n"
    bundle_manifest = {"files": {"inputs.jsonl": {"sha256": sha256(input_bytes).hexdigest()}}}
    g_commitment = {"code_sha256": {"g.py": "b" * 64}}
    g_result = {
        "status": "PASS", "manifest_sha256": manifest_sha,
        "prediction_sha256": sha256(prediction_bytes).hexdigest(),
        "r3h_singleton_stop_check": {
            "all_candidate_sets_singleton": all(row["candidate_count"] == 1 for row in g_predictions),
        },
        "row_seconds": [0.01] * len(records),
    }
    corpus = tmp_path / "data/v3/r3g/corpus-1"
    run = tmp_path / "data/v3/r3g/run-1"
    corpus.mkdir(parents=True)
    run.mkdir(parents=True)
    (corpus / "inputs.jsonl").write_bytes(input_bytes)
    (corpus / "gold.jsonl").write_bytes(gold_bytes)
    (run / "result.json").write_bytes(_canonical(g_result))

    monkeypatch.setattr(g_auth, "TRUSTED_R3G_MANIFEST_SHA256", manifest_sha)
    monkeypatch.setattr(g_auth, "load_runtime_inputs", lambda root: (records, bundle_manifest))
    monkeypatch.setattr(
        h_run, "_load_g_predictions",
        lambda root, loaded_records, manifest: (g_predictions, g_commitment, prediction_bytes),
    )
    monkeypatch.setattr(h_run, "_code_hashes", lambda root: {"h.py": "c" * 64})

    def load_gold_after_commit(root):
        h_dir = Path(root) / "data/v3/r3h/run-1"
        assert (h_dir / "predictions.jsonl").is_file()
        assert (h_dir / "prediction-commitment.json").is_file()
        rows = [_gold_row(record) for record in records]
        return rows, {}

    monkeypatch.setattr(g_auth, "load_scorer_gold", load_gold_after_commit)
    return g_predictions, prediction_bytes


def test_runner_commits_predictions_before_gold_and_enforces_one_shot(tmp_path, monkeypatch):
    records = [_record("train", "train", same_name=True), _record("tune", "dev_tune")]
    _prepare_runner(tmp_path, monkeypatch, records)

    result = h_run.run_once(tmp_path)
    run_dir = tmp_path / "data/v3/r3h/run-1"
    prediction_bytes = (run_dir / "predictions.jsonl").read_bytes()
    commitment = json.loads((run_dir / "prediction-commitment.json").read_bytes())
    report = json.loads((run_dir / "result.json").read_bytes())

    assert result["status"] == "PASS"
    assert commitment["predictions"]["sha256"] == sha256(prediction_bytes).hexdigest()
    assert report["status"] == "PASS"
    with pytest.raises(FileExistsError, match="cannot be reused"):
        h_run.run_once(tmp_path)


def test_singleton_stop_does_not_consume_h_run_id(tmp_path, monkeypatch):
    records = [_record("train", "train", focus="e2"), _record("tune", "dev_tune", focus="e2")]
    _prepare_runner(tmp_path, monkeypatch, records)

    with pytest.raises(h_run.HNotNeededError):
        h_run.run_once(tmp_path)
    assert not (tmp_path / "data/v3/r3h/run-1").exists()


def test_g_prediction_file_commitment_rejects_tampering(tmp_path, monkeypatch):
    record = _record()
    prediction = evaluate_record(record)
    prediction_bytes = _canonical(prediction)
    manifest_sha = "d" * 64
    code_hashes = {"g.py": "e" * 64}
    run_dir = tmp_path / "data/v3/r3g/run-1"
    run_dir.mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_bytes(prediction_bytes)
    (run_dir / "prediction-commitment.json").write_bytes(_canonical({
        "input_manifest_sha256": manifest_sha,
        "input_sha256": "f" * 64,
        "predictions": {"sha256": sha256(prediction_bytes).hexdigest(), "bytes": len(prediction_bytes), "rows": 1},
        "code_sha256": code_hashes,
    }))
    monkeypatch.setattr(g_auth, "TRUSTED_R3G_MANIFEST_SHA256", manifest_sha)
    monkeypatch.setattr(h_run, "_g_code_hashes", lambda root: code_hashes)
    manifest = {"files": {"inputs.jsonl": {"sha256": "f" * 64}}}

    rows, _, loaded_bytes = h_run._load_g_predictions(tmp_path, [record], manifest)
    assert rows == [prediction]
    assert loaded_bytes == prediction_bytes

    (run_dir / "predictions.jsonl").write_bytes(prediction_bytes + b" ")
    with pytest.raises(ValueError, match="commitment"):
        h_run._load_g_predictions(tmp_path, [record], manifest)
