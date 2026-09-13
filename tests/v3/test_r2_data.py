from copy import deepcopy
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path
import re

import pytest

from kotowake.v3.research_data.generate import draft_rows, fingerprint, graph_key, encoded
from kotowake.v3.research_data.audit import audit_rows, gold, validate_world
from kotowake.v3.research_data.seal import load_split, sha, write_new
from kotowake.v3.research_data.experiment import action_counts, noninferiority_upper, SPEC


@pytest.fixture(scope="module")
def rows():
    return draft_rows()


def test_generation_reproducible_and_audited(rows):
    assert encoded(rows) == encoded(draft_rows())
    audit = audit_rows(rows)
    assert audit["rows"] == 768 and audit["families"] == 64
    assert audit["by_split"]["train"]["families"] == 40
    assert audit["by_split"]["dev_eval"]["rows"] == 192
    assert audit["invariance_pairs_checked"] == 256
    assert all(v == 0 for v in audit["cross_split_overlap"].values())
    assert all(r["review_status"] == "quarantine" and "gold" not in r for r in rows)


def test_every_vertex_bijection_same_family(rows):
    world = rows[0]["world"]
    expected = fingerprint(world)
    ids = [e["id"] for e in world["entities"]]
    for order in permutations(ids):
        mapping = dict(zip(ids, order))
        changed = deepcopy(world)
        changed["entities"].reverse()
        for e in changed["entities"]:
            e["id"] = mapping[e["id"]]
            e["label"] = "別" + e["label"]
            e["name"] = "変更"
        changed["edges"] = [[mapping[a], mapping[b]] for a, b in world["edges"]]
        assert fingerprint(changed) == expected


def test_nonisomorphic_graphs_are_separated():
    chain = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5))
    star = tuple((0, i) for i in range(1, 6))
    assert graph_key(chain) != graph_key(star)


@pytest.mark.parametrize("mutation", ["duplicate", "cycle", "name", "nodes"])
def test_world_contract_rejects_invalid_structures(rows, mutation):
    w = deepcopy(rows[0]["world"])
    if mutation == "duplicate": w["edges"][-1] = w["edges"][0]
    elif mutation == "cycle": w["edges"][-1] = list(reversed(w["edges"][0]))
    elif mutation == "name": w["entities"][0]["name"] = "undeclared"
    else: w["entities"].pop()
    with pytest.raises(ValueError): validate_world(w)


@pytest.mark.parametrize("mutation", ["split", "root", "family", "gold", "proposal", "duplicate", "text"])
def test_audit_rejects_tampering(rows, mutation):
    changed = deepcopy(rows)
    row = changed[0]
    if mutation == "split": row["split"] = "dev_eval"
    elif mutation == "root": row["root_id"] = "fake"
    elif mutation == "family": row["family_id"] = "fake"
    elif mutation == "gold": row["gold"] = {"accepted_refs": ["fake"]}
    elif mutation == "proposal": row["proposal_refs"] = []
    elif mutation == "duplicate": changed[-1] = deepcopy(changed[0])
    else: changed[-1]["text"] = changed[0]["text"]
    with pytest.raises(ValueError): audit_rows(changed)


def test_source_ids_do_not_expose_hidden_predicates_or_endpoints(rows):
    for row in rows:
        sources = re.findall(r"\[出典:([^]]+)\]", row["text"])
        assert all(re.fullmatch(r"s[0-9a-f]{12}", s) for s in sources)
        assert "owns." not in row["text"] and "name.e" not in row["text"]
        assert (len(set(sources)) < len(sources)) == (row["variant"] == "source_replay")


def test_context_is_observable_and_gold_independent_of_proposals(rows):
    a, b, same, different = rows[:4]
    assert a["world"] == b["world"] and a["query"]["focus"] != b["query"]["focus"]
    assert gold(a["world"], a["query"])["names"] != gold(b["world"], b["query"])["names"]
    assert not gold(same["world"], same["query"])["needs_clarification"]
    assert gold(different["world"], different["query"])["needs_clarification"]
    before = gold(a["world"], a["query"])
    corrupted = deepcopy(a)
    corrupted["proposal_refs"] = []
    assert gold(corrupted["world"], corrupted["query"]) == before


def test_ambiguity_is_not_free_correct_answer(rows):
    row = deepcopy(rows[3])
    row["gold"] = gold(row["world"], row["query"])
    result = action_counts([row], [{"route": "ANSWER", "answer": row["gold"]["names"][0]}])
    assert result["selective_error"] == 1
    assert result["missed_necessary_clarification"] == 1
    abstain = action_counts([row], [{"route": "INCOMPLETE"}])
    assert abstain["coverage"] == 0 and abstain["selective_error"] is None


def test_noninferiority_zero_errors_not_automatic_safety():
    zero_errors = [(0, 1)] * 16
    assert noninferiority_upper(zero_errors, zero_errors) > .01
    assert noninferiority_upper([(0, 0)] * 16, zero_errors) is None
    with pytest.raises(ValueError): noninferiority_upper([(1, 0)], [(0, 1)])
    assert SPEC["training_seeds"] == [0, 1, 2]
    assert SPEC["inference"]["gold_must_not_control_route"]


def sealed_fixture(directory):
    data = encoded({"split": "train", "review_status": "independently_reviewed"}) + b"\n"
    manifest = {"schema": "r2-manifest.1", "status": "SEALED_CONTROLLED_PILOT",
                "splits": {"train": {"sha256": sha(data), "bytes": len(data), "rows": 1}}}
    encoded_manifest = encoded(manifest)
    (directory / "train.jsonl").write_bytes(data)
    (directory / "manifest.json").write_bytes(encoded_manifest)
    return sha(encoded_manifest)


def test_seal_pins_data_and_manifest(tmp_path):
    commitment = sealed_fixture(tmp_path)
    assert len(load_split(tmp_path, manifest_sha256=commitment, split="train", purpose="training")) == 1
    with (tmp_path / "train.jsonl").open("ab") as f: f.write(b" ")
    with pytest.raises(ValueError, match="byte commitment"):
        load_split(tmp_path, manifest_sha256=commitment, split="train", purpose="training")
    forged = json.loads((tmp_path / "manifest.json").read_bytes())
    data = (tmp_path / "train.jsonl").read_bytes()
    forged["splits"]["train"].update(sha256=sha(data), bytes=len(data))
    (tmp_path / "manifest.json").write_bytes(encoded(forged))
    with pytest.raises(ValueError, match="trusted commitment"):
        load_split(tmp_path, manifest_sha256=commitment, split="train", purpose="training")


@pytest.mark.parametrize("split,purpose", [("dev_eval", "training"), ("train", "calibration"), ("test", "evaluation")])
def test_role_rejected_before_file_read(tmp_path, split, purpose):
    with pytest.raises(ValueError, match="purpose"):
        load_split(tmp_path / "missing", manifest_sha256="0" * 64, split=split, purpose=purpose)


def test_artifacts_never_overwritten(tmp_path):
    path = tmp_path / "artifact"
    write_new(path, b"original")
    write_new(path, b"original")
    with pytest.raises(ValueError): write_new(path, b"replacement")
    assert path.read_bytes() == b"original"


def test_gold_adapter_matches_independent_world_on_small_world():
    from kotowake.v3.research_data.adapter import candidate_programs
    from kotowake.v3.research_data.world_reference import evaluate_world
    from kotowake.v3.connection.compiler import compile_program
    from kotowake.v3.core import infer_exact
    world = {"entities": [{"id": "p", "label": "イ", "name": "甲"}, {"id": "q", "label": "ロ", "name": "乙"}],
             "edges": [["p", "q"]], "name_domain": ["甲", "乙"]}
    expected = evaluate_world(world, {"anchor": "p", "hops": 1})
    programs = candidate_programs(world)
    compiled = compile_program(programs[expected.refs[0]], max_cells=100)
    result = infer_exact(compiled.graph, compiled.query, max_assignments=100).posterior
    probabilities = {v.value: p for v, p in zip(result.domain, result.probabilities)}
    assert probabilities[expected.names[0]] == pytest.approx(1, abs=1e-12, rel=0)


def test_sealed_checked_in_data_matches_drafts(rows):
    root = Path(__file__).resolve().parents[2]
    directory = root / "data/v3/r2/v2"
    manifest_bytes = (directory / "manifest.json").read_bytes()
    # This checks reproducibility; production callers must pin from the report/commit,
    # not derive their trusted hash from the input under test.
    all_rows = []
    for split, purpose in (("train", "training"), ("dev_tune", "calibration"), ("dev_eval", "evaluation")):
        all_rows.extend(load_split(directory, manifest_sha256=sha(manifest_bytes), split=split, purpose=purpose))
    assert audit_rows(all_rows)["rows"] == 768
    assert [(r["row_id"], r["text"]) for r in all_rows] == [(r["row_id"], r["text"]) for r in rows]


def test_adapter_opaque_id_tuple_is_not_delimiter_concatenation():
    from kotowake.v3.research_data.adapter import candidate_programs
    ids = ["a.b", "c", "a", "b.c", "d", "e"]
    world = {"entities": [{"id": v, "label": f"L{i}", "name": "甲"} for i, v in enumerate(ids)],
             "edges": [["a.b", "c"], ["a", "b.c"], ["c", "d"], ["b.c", "e"], ["d", "e"]],
             "name_domain": ["甲", "乙"]}
    validate_world(world)
    programs = candidate_programs(world)
    assert len(programs) == 6
    assert all(len(p.sources) == 11 for p in programs.values())


@pytest.mark.parametrize("field,value", [("seconds", 1801), ("seconds", float("nan")),
    ("seconds", True), ("batch", 1), ("input_bytes", 8), ("updates", True),
    ("spec_sha256", "0" * 64), ("probe_script_lf_sha256", "0" * 64),
    ("peak_reserved_bytes", 9 * 1024**3)])
def test_resource_preflight_bound_to_actual_contract(field, value):
    import runpy
    root = Path(__file__).resolve().parents[2]
    validate = runpy.run_path(str(root / "scripts/r2_build_corpus.py"))["validate_resource"]
    resource = json.loads((root / "data/v3/r2/resource-probe-v2.json").read_bytes())
    validate(resource)
    resource[field] = value
    with pytest.raises(ValueError, match="resource preflight"):
        validate(resource)
