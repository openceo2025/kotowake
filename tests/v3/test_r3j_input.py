import pytest

from kotowake.v3.r3j.input import BOS, EOS, SLOT, UNK, Tokenizer, encode_slots


def text(labels=("丙", "甲", "乙", "丁", "戊", "己"), names=("春", "夏")):
    return (f"名前は『{names[0]}』『{names[1]}』。"
            + "".join(f"個体『{label}』。" for label in labels)
            + f"『{labels[2]}』が『{labels[0]}』を所有。『{labels[0]}』の名前は『{names[1]}』。")


def test_slots_follow_first_seen_labels_and_declared_names():
    item = encode_slots(text(), Tokenizer("bytes"))
    assert item.names == ("春", "夏")
    assert item.labels == ("丙", "甲", "乙", "丁", "戊", "己")
    assert item.tokens[0] == BOS and item.tokens[-1] == EOS
    assert len(item.tokens) == len(item.slots)
    quoted = [slot for slot in item.slots if slot >= 0]
    assert quoted == [6, 7, 0, 1, 2, 3, 4, 5, 2, 0, 0, 7]
    assert all((token == SLOT) == (slot >= 0) for token, slot in zip(item.tokens, item.slots))


@pytest.mark.parametrize("kind", ["bytes", "chars"])
def test_quoted_surface_never_reaches_the_model(kind):
    tokenizer = Tokenizer.fit(kind, [text()])
    base = encode_slots(text(), tokenizer)
    renamed = encode_slots(text(labels=("別丙", "x", "ながい呼称", "Q", "戊戊", "z"),
                                names=("ミオ", "レン")), tokenizer)
    assert renamed.tokens == base.tokens
    assert renamed.slots == base.slots
    assert renamed.unknown_tokens == 0


def test_character_vocabulary_ignores_quotes_and_counts_unknowns():
    tokenizer = Tokenizer.fit("chars", [text()])
    assert "丙" not in tokenizer.characters and "春" not in tokenizer.characters
    assert "『" in tokenizer.characters and "所" in tokenizer.characters
    restored = Tokenizer.from_json(tokenizer.to_json())
    assert restored.characters == tokenizer.characters
    assert restored.vocabulary_size == tokenizer.vocabulary_size
    unseen = encode_slots(text() + "未知", tokenizer)
    assert unseen.unknown_tokens == 2
    assert unseen.tokens[-3:-1] == (UNK, UNK)
    assert len(encode_slots(text(), tokenizer).tokens) < len(encode_slots(text(), Tokenizer("bytes")).tokens)


def test_rejects_non_text_and_broken_inventories():
    tokenizer = Tokenizer("bytes")
    with pytest.raises(TypeError):
        encode_slots({"text": text()}, tokenizer)
    with pytest.raises(ValueError, match="inventory"):
        encode_slots("『春』『夏』『甲』", tokenizer)
    with pytest.raises(ValueError, match="distinct"):
        encode_slots(text(names=("春", "春")), tokenizer)
    with pytest.raises(ValueError, match="six distinct"):
        encode_slots(text(labels=("丙", "甲", "乙", "丁", "戊", "丙")), tokenizer)
    with pytest.raises(ValueError):
        Tokenizer("words")
    with pytest.raises(ValueError):
        Tokenizer("bytes", ("a",))
