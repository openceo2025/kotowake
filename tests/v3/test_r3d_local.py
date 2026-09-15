from copy import deepcopy
import pytest
import torch

from kotowake.v3.r3d.data import encode, quartet, schedule
from kotowake.v3.r3d.model import batch, DepthModel
from kotowake.v3.r3d.run import metrics, state_digest
from kotowake.v3.research_data.generate import render


def source():
    world = {"entities": [{"id": str(i), "label": "試験"+str(i), "name": "あ"} for i in range(4)],
             "name_domain": ["あ", "い"], "edges": [[str(i), str(i+1)] for i in range(3)]}
    query = {"anchor": "0", "hops": 3, "focus": None}
    return {"world": world, "query": query, "variant": "depth", "render_options": {},
            "row_id": "synthetic", "family_id": "synthetic", "split": "train", "text": render(world, query)}


def test_quartet_only_changes_digit():
    original = source()
    before = deepcopy(original)
    rows = quartet(original)
    assert original == before
    assert [r["depth"] for r in rows] == list(range(4))
    assert len({r["family_id"] for r in rows}) == 1
    for r in rows:
        assert r["text"].replace(f"ちょうど{r['depth']}回", "ちょうど3回") == original["text"]


def test_quartet_rejects_missing_path():
    value = source()
    value["world"]["edges"].pop()
    value["text"] = render(value["world"], value["query"])
    with pytest.raises(ValueError, match="reachability"):
        quartet(value)


def test_utf8_span_and_special_masks():
    text = "事実は日本語。\n起点は猫。\nちょうど2回。"
    tokens, (start, stop) = encode(text)
    assert bytes(tokens[start:stop]).decode() == "起点は猫。\nちょうど2回。"
    t, g, q = batch([text, "起点は犬。"], "cpu")
    assert int(g[0].sum()) == len(text.encode())
    assert not g[t.eq(256) | t.eq(257) | t.eq(258)].any()
    assert (q <= g).all()
    assert t.shape == g.shape == q.shape


@pytest.mark.parametrize("text", ["質問なし", "起点は猫。\n起点は犬。", "あ"*700+"\n起点は猫。"])
def test_invalid_text_closed(text):
    with pytest.raises(ValueError):
        encode(text)


def test_labels_not_accepted_as_input():
    with pytest.raises(TypeError):
        encode({"text": "起点は猫。", "depth": 2})


def test_batches_balanced_and_paired():
    a = schedule(0)
    assert a == schedule(0) and a != schedule(1)
    assert len(a) == 2000
    for indices in a:
        assert len(set(indices)) == 8
        assert sorted(i % 4 for i in indices) == [0, 0, 1, 1, 2, 2, 3, 3]
        assert len({i//4 for i in indices}) == 2


def test_pooling_only_difference_and_encoder_gradient():
    torch.manual_seed(0)
    model = DepthModel()
    initial = state_digest(model.state_dict(), True)
    inputs = batch(["起点は猫。ちょうど1回。"], "cpu")
    # Without preceding facts both public masks cover the same body.
    assert torch.equal(inputs[1], inputs[2])
    assert torch.equal(model(*inputs, "G"), model(*inputs, "Q"))
    loss = torch.nn.functional.cross_entropy(model(*inputs, "Q"), torch.tensor([1]))
    loss.backward()
    assert model.encoder.layers[0].linear1.weight.grad.abs().sum() > 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    optimizer.step()
    assert state_digest(model.state_dict(), True) != initial


def test_metric_quartets_and_nll():
    rows = [{"depth": d, "family_id": str(f), "row_id": f"{f}-{d}"} for f in range(2) for d in range(4)]
    x = torch.eye(4).repeat(2, 1)*8
    m = metrics(x, rows)
    assert m["correct"] == 8 and m["quartets_correct"] == 2
    assert m["recall"] == [1.]*4
    x[0] = torch.tensor([0., 9., 0., 0.])
    m = metrics(x, rows)
    assert m["correct"] == 7 and m["quartets_correct"] == 1
    x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        metrics(x, rows)


def test_source_count_mismatch_closed(monkeypatch, tmp_path):
    from kotowake.v3.r3d import data
    monkeypatch.setattr(data, "authenticate", lambda root: ({"train": [source()], "dev_tune": []}, []))
    with pytest.raises(ValueError, match="count"):
        data.prepare(tmp_path)
    assert not (tmp_path / "data").exists()


def test_existing_run_refused_before_data_or_cuda(monkeypatch, tmp_path):
    from kotowake.v3.r3d import run
    (tmp_path / "data/v3/r3d/run-1").mkdir(parents=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("must reject before data/CUDA")
    monkeypatch.setattr(run, "prepare", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    with pytest.raises(ValueError, match="existing run"):
        run.run(tmp_path)


def test_memory_and_time_stop(monkeypatch):
    from kotowake.v3.r3d import run
    from types import SimpleNamespace
    monkeypatch.setattr(run.resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=1024))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(run.time, "perf_counter", lambda: 301.)
    with pytest.raises(RuntimeError, match="300-second"):
        run.guard(0.)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 9*1024**3)
    with pytest.raises(RuntimeError, match="8GiB"):
        run.guard()


def test_no_overwrite_artifact(tmp_path):
    from kotowake.v3.r3d.data import save
    path = tmp_path / "result.json"
    save(path, {"x": 1})
    save(path, {"x": 1})
    with pytest.raises(ValueError, match="overwrite"):
        save(path, {"x": 2})
