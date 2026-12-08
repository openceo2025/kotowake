import random

import pytest
import torch

from kotowake.v3.learning.execution import execute_heads
from kotowake.v3.r3j.input import Tokenizer, encode_slots
from kotowake.v3.r3j.model import SlotBindingModel, collate, learning_rate


def text(labels=("丙", "甲", "乙", "丁", "戊", "己"), names=("春", "夏"), extra=""):
    return (f"名前は『{names[0]}』『{names[1]}』。"
            + "".join(f"個体『{label}』。" for label in labels)
            + f"『{labels[2]}』が『{labels[0]}』を所有。{extra}")


@pytest.fixture
def tokenizer():
    return Tokenizer.fit("chars", [text(extra="追加の文。")])


def test_collate_pools_true_slots_and_permutes_only_keys(tokenizer):
    items = [encode_slots(text(), tokenizer), encode_slots(text(extra="追加の文。"), tokenizer)]
    tokens, keys, pools = collate(items, "cpu")
    assert tokens.shape == keys.shape == (2, len(items[1].tokens))
    assert pools.shape == (2, 8, tokens.shape[1])
    assert torch.allclose(pools.sum(-1), torch.ones(2, 8))
    first = [int(k) for k, slot in zip(keys[0], items[0].slots) if slot >= 0]
    assert first == [7, 8, 1, 2, 3, 4, 5, 6, 3, 1]
    unquoted = torch.tensor([slot < 0 for slot in items[0].slots]
                            + [True] * (tokens.shape[1] - len(items[0].slots)))
    assert int(keys[0][unquoted].abs().sum()) == 0

    _, shuffled, shuffled_pools = collate(items, "cpu", rng=random.Random(3))
    assert torch.equal(shuffled_pools, pools)
    assert not torch.equal(shuffled, keys)
    for row, item in enumerate(items):
        mapping = {}
        for position, slot in enumerate(item.slots):
            if slot >= 0:
                assert mapping.setdefault(slot, int(shuffled[row, position])) == int(shuffled[row, position])
        assert sorted(mapping[slot] for slot in range(6)) == [1, 2, 3, 4, 5, 6]
        assert sorted(mapping[slot] for slot in (6, 7)) == [7, 8]

    _, anonymous, _ = collate(items, "cpu", identity=False, rng=random.Random(3))
    assert set(anonymous.unique().tolist()) == {0, 1, 7}


@pytest.mark.parametrize("attention_pool", [True, False])
def test_heads_keep_the_r3_executor_interface(tokenizer, attention_pool):
    torch.manual_seed(0)
    model = SlotBindingModel(tokenizer.vocabulary_size, attention_pool=attention_pool).eval()
    item = encode_slots(text(), tokenizer)
    with torch.inference_mode():
        heads = model(*collate([item, item], "cpu"))
    shapes = {key: tuple(value.shape) for key, value in heads.items()}
    assert shapes == {"name": (2, 6, 2), "edge": (2, 6, 6), "anchor": (2, 6), "focus": (2, 7),
                      "hops": (2, 4), "direct": (2, 2)}
    result = execute_heads(item.labels, item.names,
                           {key: value[0].tolist() for key, value in heads.items()})
    assert result["world"] is not None
    assert result["direct"]["complete"]


def test_padding_and_renaming_do_not_change_a_prediction(tokenizer):
    torch.manual_seed(0)
    model = SlotBindingModel(tokenizer.vocabulary_size).eval()
    short = encode_slots(text(), tokenizer)
    renamed = encode_slots(text(labels=("x", "別甲", "ながい", "Q", "戊戊", "z"), names=("ミオ", "レン")),
                           tokenizer)
    longer = encode_slots(text(extra="追加の文。"), tokenizer)
    with torch.inference_mode():
        alone = model(*collate([short], "cpu"))
        padded = model(*collate([short, longer], "cpu"))
        other = model(*collate([renamed], "cpu"))
    for key in alone:
        assert torch.allclose(alone[key][0], padded[key][0], atol=1e-5)
        assert torch.equal(alone[key], other[key])


def test_learning_rate_schedule_endpoints():
    long = {"updates": 3000, "lr": 1e-3, "warmup": 100, "cosine": True}
    assert learning_rate(0, long) == pytest.approx(1e-5)
    assert learning_rate(99, long) == pytest.approx(1e-3, rel=5e-3)
    assert learning_rate(1500, long) == pytest.approx(5e-4)
    assert learning_rate(2999, long) < 1e-8
    flat = {"updates": 500, "lr": 3e-4, "warmup": 0, "cosine": False}
    assert {learning_rate(step, flat) for step in (0, 250, 499)} == {3e-4}
