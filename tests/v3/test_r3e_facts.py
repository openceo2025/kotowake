"""Offline invariants for the bounded R3-E experiment."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from kotowake.v3.r3e.data import WORDS, candidates, corpus, payload, save, schedule
from kotowake.v3.r3e.model import FactModel, batch
from kotowake.v3.r3e.run import check_review, fingerprints, guard, metrics, run, state_digest
from kotowake.v3.r3e.worlds import assemble, extract, score_world


def test_corpus_contrast_balance_and_split():
    train, dev = corpus("train"), corpus("dev_tune")
    assert len(train) == len(dev) == 224
    assert not set(WORDS["train"]) & set(WORDS["dev_tune"])
    assert not {r["text"] for r in train} & {r["text"] for r in dev}
    assert not {r["group"] for r in train} & {r["group"] for r in dev}
    for rows in (train, dev):
        assert [sum(r["gold_index"] == i for r in rows) for i in range(4)] == [56]*4
        for offset in range(0, 224, 8):
            group = rows[offset:offset+8]
            assert len({r["group"] for r in group}) == 1
            assert [r["gold_index"] for r in group] == [0, 0, 1, 1, 2, 2, 3, 3]
            a, b = group[0]["group"].split("/")
            assert group[0]["gold"] == ["Name", a, b]
            assert group[4]["gold"] == ["Owns", a, b]
            assert group[6]["gold"] == ["Owns", b, a]


def test_quote_masks_are_bytes_not_characters_or_specials():
    text = "『長い名前』は識別呼称『短』の個体の名前です。"
    values, spans, choices = candidates(text)
    quoted = [bytes(values[a:b]).decode() for a, b in spans]
    assert quoted == sorted(["長い名前", "短"])
    assert choices == [(p, x, y) for p in ("Name", "Owns")
                       for x, y in (tuple(quoted), tuple(reversed(quoted)))]
    tokens, whole, quotes = batch([text, "『a』と『b』"], "cpu")
    assert not whole[:, 0].any() and not quotes[:, :, 0].any()
    assert not whole[tokens.eq(256) | tokens.eq(258)].any()
    assert not quotes[1, :, 1+len("『a』と『b』".encode()):].any()
    for j, value in enumerate(quoted):
        assert int(quotes[0, j].sum()) == len(value.encode())


@pytest.mark.parametrize("text", ["", "『a』", "『a』『a』", "『』『b』", "『a』『b』『c』",
                                  "『a『b』』『c』", "『a』『b』\n", "『a』『b』』", "『a』『b』" + "長"*700])
def test_malformed_boundary_rejected(text):
    with pytest.raises(ValueError):
        candidates(text)


def test_lexical_sort_not_text_order_and_no_semantic_filter_claim():
    assert candidates("『z』から『a』")[2] == candidates("『a』から『z』")[2]
    # Structural boundary intentionally does NOT certify positive semantics.
    assert len(candidates("『a』は『b』を所有していません。")[2]) == 4


def test_schedule_fixed_two_whole_groups():
    rows = corpus("train")
    batches = schedule(rows, 0)
    assert batches == schedule(rows, 0) and batches != schedule(rows, 1)
    assert len(batches) == 2000
    for indices in batches:
        assert len(indices) == len(set(indices)) == 16
        assert len({rows[i]["group"] for i in indices}) == 2
        assert [sum(rows[i]["gold_index"] == k for i in indices) for k in range(4)] == [4]*4
    with pytest.raises(ValueError):
        schedule(rows[:-1], 0)


def test_text_only_model_shape_gradients_and_update():
    torch.set_num_threads(4)
    torch.manual_seed(77)
    model = FactModel()
    rows = corpus("train")[:8]
    inputs = batch([r["text"] for r in rows], "cpu")
    logits = model(*inputs)
    assert logits.shape == (8, 4) and torch.isfinite(logits).all()
    before = state_digest(model.state_dict(), True)
    torch.nn.functional.cross_entropy(logits, torch.tensor([r["gold_index"] for r in rows])).backward()
    for prefix in ("tokens.", "positions.", "encoder.", "predicates.", "scorer."):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if n.startswith(prefix))
    torch.optim.AdamW(model.parameters(), lr=.001).step()
    assert before != state_digest(model.state_dict(), True)
    with pytest.raises(ValueError):
        model(inputs[0], inputs[1], torch.zeros_like(inputs[2]))


def test_metrics_ties_and_predicate_vs_roles():
    rows = corpus("train")[:8]
    tied = metrics(torch.zeros(8, 4), rows)
    assert tied["ties"] == 8 and tied["predictions"] == [0]*8
    assert tied["correct"] == 2 and tied["oracle_reachable"] == 8
    perfect = torch.full((8, 4), -5.)
    for i, r in enumerate(rows):
        perfect[i, r["gold_index"]] = 5.
    result = metrics(perfect, rows)
    assert result["correct"] == 8 and result["groups_correct"] == 1
    assert result["predicate_correct"] == result["role_order_correct"] == 8
    with pytest.raises(ValueError):
        metrics(torch.full((8, 4), float("nan")), rows)


def test_source_extraction_deduplicates_and_rejects_conflicting_replay():
    assert extract("header\n[出典:s1] 『a』『b』\nquestion\n[出典:s1] 『a』『b』") == [{"source": "s1", "text": "『a』『b』"}]
    with pytest.raises(ValueError):
        extract("[出典:s1] A\n[出典:s1] B")
    with pytest.raises(ValueError):
        extract("[出典:s1]no space")
    with pytest.raises(ValueError):
        extract("question only")


def test_assembly_keeps_conflicts_and_direction_and_typed_values():
    rows = [{"source": "a", "fact": ["Name", "x", "y"]},
            {"source": "b", "fact": ["Name", "x", "z"]},
            {"source": "c", "fact": ["Owns", "y", "x"]}]
    world = assemble(rows + [rows[0]])
    assert world["names"] == [["x", "y"], ["x", "z"]]
    assert world["name_conflicts"] == ["x"] and world["edges"] == [["y", "x"]]
    assert len(world["sources"]) == 3
    with pytest.raises(ValueError):
        assemble(rows + [{"source": "a", "fact": ["Name", "x", "z"]}])
    with pytest.raises(ValueError):
        assemble([{"source": "a", "fact": ["Dog", "x", "z"]}])


def test_scorer_requires_all_names_edges_sources_no_gold_completion():
    gold = {"entities": [{"id": "e0", "label": "犬", "name": "ハル"},
                         {"id": "e1", "label": "人", "name": "アキ"}], "edges": [["e1", "e0"]]}
    text_facts = [("識別呼称『犬』の個体の名前は『ハル』です。", ["Name", "犬", "ハル"]),
                  ("識別呼称『人』の個体の名前は『アキ』です。", ["Name", "人", "アキ"]),
                  ("識別呼称『人』の個体が、識別呼称『犬』の個体を所有しています。", ["Owns", "人", "犬"])]
    records = [{"source": "s"+sha256(t.encode()).hexdigest()[:12], "fact": f} for t, f in text_facts]
    assert all(score_world(assemble(records), gold).values())
    extra = records + [{"source": "other", "fact": ["Owns", "犬", "人"]}]
    assert not score_world(assemble(extra), gold)["edges_exact"]
    wrong = deepcopy(records)
    wrong[0]["source"] = "wrong"
    result = score_world(assemble(wrong), gold)
    assert result["names_exact"] and result["edges_exact"] and not result["document_exact"]
    assert not score_world(assemble(records[1:]), gold)["names_exact"]


def test_artifact_overwrite_rejected(tmp_path):
    path = tmp_path / "x.json"
    save(path, {"a": 1})
    save(path, {"a": 1})
    with pytest.raises(ValueError):
        save(path, {"a": 2})


def test_existing_run_rejected_before_authentication(tmp_path, monkeypatch):
    (tmp_path / "data/v3/r3e/run-1").mkdir(parents=True)
    monkeypatch.setattr("kotowake.v3.r3e.run.prepare", lambda _: pytest.fail("must not prepare"))
    with pytest.raises(ValueError, match="existing run"):
        run(tmp_path)


def test_review_binding_before_cuda(tmp_path):
    folder = tmp_path / "data/v3/r3e"
    save(folder / "corpus-1/manifest.json", {})
    # Fingerprinting also requires declared source dependencies.
    for name in ("docs/v3/tasks/R3-E-local-facts.md", "src/kotowake/v3/r3b/auth.py", "src/kotowake/v3/research_data/seal.py"):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("test", encoding="utf-8")
    review = {"status": "APPROVED_TO_RUN", "reviewer": "independent-test", "source": fingerprints(tmp_path),
              "corpus_manifest_sha256": sha256(payload({})).hexdigest()}
    save(folder / "review.json", review)
    assert check_review(tmp_path) == review
    (tmp_path / "docs/v3/tasks/R3-E-local-facts.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        check_review(tmp_path)


def test_resource_time_and_memory_stops(monkeypatch):
    monkeypatch.setattr("kotowake.v3.r3e.run.torch.cuda.max_memory_reserved", lambda: 0)
    monkeypatch.setattr("kotowake.v3.r3e.run.time.perf_counter", lambda: 301.)
    with pytest.raises(RuntimeError, match="300-second"):
        guard(0.)
    monkeypatch.setattr("kotowake.v3.r3e.run.torch.cuda.max_memory_reserved", lambda: 9*1024**3)
    with pytest.raises(RuntimeError, match="8GiB"):
        guard()
