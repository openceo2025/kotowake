"""Synthetic contract tests for the R3-G structured oracle route."""
from fractions import Fraction
import json

import pytest

from kotowake.v3.r3g import auth
from kotowake.v3.r3g.route import enumerate_targets, evaluate_record, validate_world_query
from kotowake.v3.r3g.run import run_once
from kotowake.v3.research_data.world_reference import evaluate_world


def world(names=None):
    values = names or {"e0": "A", "e1": "B", "e2": "A", "e3": "A", "e4": "B", "e5": "A"}
    return {
        "entities": [{"id": f"e{i}", "label": f"label-{i}", "name": values[f"e{i}"]} for i in range(6)],
        "edges": [["e0", "e1"], ["e1", "e2"], ["e1", "e3"], ["e2", "e4"], ["e3", "e5"]],
        "name_domain": ["A", "B"],
    }


def record(row_id="row-1", split="train", names=None, query=None):
    return {"row_id": row_id, "split": split, "world": world(names),
            "query": query or {"anchor": "e0", "hops": 2, "focus": None}}


def test_exact_hop_targets_keep_distinct_entities_and_witnesses():
    ids, edges, _, _ = validate_world_query(world(), record()["query"])
    found = enumerate_targets(ids, edges, record()["query"])
    assert found == (("e2", (("e0", "e1", "e2"),)),
                     ("e3", (("e0", "e1", "e3"),)))
    one_hop = enumerate_targets(ids, edges, {"anchor": "e0", "hops": 1, "focus": None})
    assert tuple(row[0] for row in one_hop) == ("e1",)
    focus = enumerate_targets(ids, edges, {"anchor": "e0", "hops": 2, "focus": "e3"})
    assert focus == (("e3", (("e0", "e1", "e3"),)),)


def test_r1_answers_when_distinct_referents_share_a_name():
    result = evaluate_record(record(names={"e0": "A", "e1": "B", "e2": "A", "e3": "A", "e4": "B", "e5": "B"}))
    assert result["candidate_count"] == 2
    assert result["route"] == "ANSWER"
    assert result["answer"] == "A"
    assert result["unresolved_mass"] == [0, 1]
    assert all(candidate["status"] == "OK" and candidate["trace"] for candidate in result["candidates"])
    assert dict(zip(result["domain"], result["masses"])) == {"A": 1.0, "B": 0.0}


def test_r1_clarifies_when_referents_have_different_names():
    result = evaluate_record(record(names={"e0": "A", "e1": "B", "e2": "A", "e3": "B", "e4": "A", "e5": "B"}))
    assert result["route"] == "CLARIFY"
    assert result["answer"] is None
    assert dict(zip(result["domain"], result["masses"])) == {"A": 0.5, "B": 0.5}


@pytest.mark.parametrize("mutate", [
    lambda w, q: w.update(extra=True),
    lambda w, q: w["edges"].__setitem__(4, ["e3", "e1"]),
    lambda w, q: w["edges"].__setitem__(4, ["e2", "e4"]),
    lambda w, q: w["entities"][5].update(name="C"),
    lambda w, q: w["entities"][5].update(label=w["entities"][0]["label"]),
    lambda w, q: q.update(hops=True),
    lambda w, q: q.update(focus="e5"),
])
def test_world_and_query_contract_fail_closed(mutate):
    item = record()
    query = dict(item["query"])
    malformed = json.loads(json.dumps(item["world"]))
    mutate(malformed, query)
    with pytest.raises((TypeError, ValueError)):
        ids, edges, _, _ = validate_world_query(malformed, query)
        enumerate_targets(ids, edges, query)


def test_enumerator_itself_rejects_duplicate_edges_and_cycles():
    ids = tuple(f"e{i}" for i in range(6))
    query = {"anchor": "e0", "hops": 2, "focus": None}
    with pytest.raises(ValueError, match="unique"):
        enumerate_targets(ids, (("e0", "e1"), ("e0", "e1"), ("e1", "e2"), ("e2", "e3"), ("e3", "e4")), query)
    with pytest.raises(ValueError, match="DAG"):
        enumerate_targets(ids, (("e0", "e1"), ("e1", "e2"), ("e2", "e0"), ("e3", "e4"), ("e4", "e5")), query)


def _source_row(row_id, split, names):
    return {"row_id": row_id, "split": split, "root_id": "root-" + row_id,
            "family_id": "family-" + row_id, "world": world(names),
            "query": {"anchor": "e0", "hops": 2, "focus": None},
            "gold": {"accepted_refs": ["e2", "e3"], "answer_sort": "name",
                     "names": sorted({names["e2"], names["e3"]}),
                     "needs_clarification": names["e2"] != names["e3"],
                     "probabilities": [[1, 2], [1, 2]] if names["e2"] != names["e3"] else [[1, 1]]}}


def test_bundle_is_deterministic_and_separates_runtime_from_scorer(tmp_path, monkeypatch):
    rows = {"train": [_source_row("tr", "train", {"e0": "A", "e1": "B", "e2": "A", "e3": "B", "e4": "A", "e5": "B"})],
            "dev_tune": [_source_row("dv", "dev_tune", {"e0": "A", "e1": "B", "e2": "A", "e3": "A", "e4": "B", "e5": "B"})]}
    monkeypatch.setattr(auth, "EXPECTED_SPLITS", {"train": 1, "dev_tune": 1})
    monkeypatch.setattr(auth, "_load_r2_rows", lambda root: rows)
    root1, root2 = tmp_path / "one", tmp_path / "two"
    first = auth.prepare_bundle(root1)
    second = auth.prepare_bundle(root2)
    assert first["manifest_sha256"] == second["manifest_sha256"]
    base = root1 / "data/v3/r3g/corpus-1"
    runtime_rows = [json.loads(line) for line in (base / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    scorer_rows = [json.loads(line) for line in (base / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(set(row) == {"row_id", "split", "world", "query"} for row in runtime_rows)
    assert all(set(row["gold"]) == {"accepted_refs", "names", "probabilities", "needs_clarification"}
               for row in scorer_rows)
    monkeypatch.setattr(auth, "TRUSTED_R3G_MANIFEST_SHA256", first["manifest_sha256"])
    loaded, manifest = auth.load_runtime_inputs(root1)
    assert [row["row_id"] for row in loaded] == ["tr", "dv"]
    assert manifest["files"]["inputs.jsonl"]["rows"] == 2
    gold, _ = auth.load_scorer_gold(root1)
    assert len(gold) == 2


def test_bundle_runtime_reader_rejects_tampered_input(tmp_path, monkeypatch):
    rows = {"train": [_source_row("tr", "train", {"e0": "A", "e1": "B", "e2": "A", "e3": "B", "e4": "A", "e5": "B"})],
            "dev_tune": [_source_row("dv", "dev_tune", {"e0": "A", "e1": "B", "e2": "A", "e3": "A", "e4": "B", "e5": "B"})]}
    monkeypatch.setattr(auth, "EXPECTED_SPLITS", {"train": 1, "dev_tune": 1})
    monkeypatch.setattr(auth, "_load_r2_rows", lambda root: rows)
    result = auth.prepare_bundle(tmp_path)
    monkeypatch.setattr(auth, "TRUSTED_R3G_MANIFEST_SHA256", result["manifest_sha256"])
    path = tmp_path / "data/v3/r3g/corpus-1/inputs.jsonl"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="commitment"):
        auth.load_runtime_inputs(tmp_path)


def test_runner_persists_all_predictions_before_scorer_access_and_is_one_shot(tmp_path, monkeypatch):
    records = [record("train-1", "train", names={"e0": "A", "e1": "B", "e2": "A", "e3": "B", "e4": "A", "e5": "B"}),
               record("dev-1", "dev_tune", names={"e0": "A", "e1": "B", "e2": "A", "e3": "A", "e4": "B", "e5": "B"})]
    refs = [evaluate_world(row["world"], row["query"]) for row in records]
    gold = [{"row_id": row["row_id"], "gold": {
        "accepted_refs": list(ref.refs), "names": list(ref.names),
        "probabilities": [[prob.numerator, prob.denominator] for prob in ref.probabilities],
        "needs_clarification": ref.needs_clarification,
    }} for row, ref in zip(records, refs)]
    monkeypatch.setattr(auth, "TRUSTED_R3G_MANIFEST_SHA256", "a" * 64)
    input_bytes = b"inputs\n"
    gold_bytes = b"gold\n"
    corpus = tmp_path / "data/v3/r3g/corpus-1"
    corpus.mkdir(parents=True)
    (corpus / "inputs.jsonl").write_bytes(input_bytes)
    (corpus / "gold.jsonl").write_bytes(gold_bytes)
    monkeypatch.setattr(auth, "load_runtime_inputs", lambda root: (records, {"files": {"inputs.jsonl": {"sha256": "b" * 64}}}))

    def scorer_loader(root):
        run_dir = tmp_path / "data/v3/r3g/run-1"
        assert (run_dir / "predictions.jsonl").is_file()
        assert (run_dir / "prediction-commitment.json").is_file()
        return gold, {}

    monkeypatch.setattr(auth, "load_scorer_gold", scorer_loader)
    monkeypatch.setattr("kotowake.v3.r3g.run._code_hashes", lambda root: {"test": "c" * 64})
    result = run_once(tmp_path)
    assert result["status"] == "PASS"
    assert result["split_summary"]["train"]["passed"] == 1
    assert result["split_summary"]["dev_tune"]["passed"] == 1
    with pytest.raises(FileExistsError):
        run_once(tmp_path)


def test_unpinned_runner_preflight_does_not_consume_one_shot_id(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "TRUSTED_R3G_MANIFEST_SHA256", "UNPINNED")
    with pytest.raises(ValueError, match="not set"):
        run_once(tmp_path)
    assert not (tmp_path / "data/v3/r3g/run-1").exists()
