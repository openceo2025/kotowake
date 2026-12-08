import inspect

import torch

from kotowake.v3.learning.model import batch_inputs
from kotowake.v3.r3i.input import (
    Arm, canonical_decoded_world, canonical_target, encode_for_arm, target_for_model,
)
from kotowake.v3.r3i.runner import TextPredictor


LABELS = ("丙", "甲", "乙", "丁", "戊", "己")
TEXT = ("名前『春』『夏』。" + "関係" + "、".join(f"『{value}』" for value in LABELS)
        + "。再掲『丙』。")


def row():
    entities = [{"id": f"e{i}", "label": label,
                 "name": "春" if i % 2 == 0 else "夏"}
                for i, label in enumerate(LABELS)]
    return {
        "row_id": "synthetic-row", "family_id": "synthetic-family", "split": "dev_tune",
        "text": TEXT,
        "world": {"entities": entities,
                  "edges": [["e0", "e1"], ["e1", "e2"], ["e2", "e3"],
                            ["e3", "e4"], ["e4", "e5"]]},
        "query": {"anchor": "e0", "focus": "e3", "hops": 3},
        "gold": {"names": ["夏"], "probabilities": [[1, 1]]},
    }


def _semantic_target(encoded):
    source = row()
    target = target_for_model(source, encoded)
    return {
        "names": {encoded.labels[index]: encoded.names[name_index]
                  for index, name_index in enumerate(target["name"])},
        "edges": {(encoded.labels[left], encoded.labels[right])
                  for left, values in enumerate(target["edge"])
                  for right, value in enumerate(values) if value},
        "anchor": encoded.labels[target["anchor"]],
        "focus": None if target["focus"] == 0 else encoded.labels[target["focus"] - 1],
        "hops": target["hops"],
        "direct": {name: target["direct"][index] for index, name in enumerate(encoded.names)},
    }


def test_arms_have_declared_byte_and_slot_order_contrasts():
    legacy = encode_for_arm(TEXT, Arm.LEGACY_RAW_SORTED)
    raw = encode_for_arm(TEXT, Arm.RAW_FIRST_SEEN)
    opaque = encode_for_arm(TEXT, Arm.OPAQUE_LENGTH_PRESERVING)
    short = encode_for_arm(TEXT, Arm.OPAQUE_SHORT)

    assert legacy.labels == tuple(sorted(LABELS))
    assert raw.labels == LABELS
    assert opaque.labels == raw.labels == short.labels
    assert legacy.names == raw.names == opaque.names == short.names == ("春", "夏")
    assert bytes(raw.text_input.tokens[1:-1]) == TEXT.encode("utf-8")
    assert len(opaque.text_input.tokens) == len(raw.text_input.tokens)
    assert len(short.text_input.tokens) < len(raw.text_input.tokens)

    opaque_body = bytes(opaque.text_input.tokens[1:-1])
    short_body = bytes(short.text_input.tokens[1:-1])
    for value in LABELS + ("春", "夏"):
        assert value.encode("utf-8") not in opaque_body
        assert value.encode("utf-8") not in short_body
    assert "『".encode() in opaque_body and "』".encode() in opaque_body


def test_opaque_pool_positions_keep_exact_quote_identity_and_byte_offsets():
    raw = encode_for_arm(TEXT, Arm.RAW_FIRST_SEEN).text_input
    opaque = encode_for_arm(TEXT, Arm.OPAQUE_LENGTH_PRESERVING).text_input
    short = encode_for_arm(TEXT, Arm.OPAQUE_SHORT).text_input
    for item in (raw, opaque, short):
        assert len(item.positions) == 8
        assert all(pool for pool in item.positions)
    repeated_slot = opaque.labels.index("丙")
    assert len(opaque.positions[repeated_slot]) == len("丙".encode()) * 2
    short_slot = short.labels.index("丙")
    assert len(short.positions[short_slot]) == 2
    assert all(opaque.tokens[index] == ord("_")
               for index in opaque.positions[repeated_slot])
    assert all(short.tokens[index] == ord("_")
               for index in short.positions[short_slot])


def test_all_slot_targets_and_decoded_worlds_round_trip_to_same_identity():
    source = row()
    items = [encode_for_arm(TEXT, arm) for arm in Arm]
    targets = [_semantic_target(item) for item in items]
    assert all(target == targets[0] for target in targets[1:])
    assert all(canonical_target(source, item)["edges_by_label"] == targets[0]["edges"]
               for item in items)

    canonical_worlds = []
    for item in items:
        names_by_label = targets[0]["names"]
        name_indices = [item.names.index(names_by_label[label]) for label in item.labels]
        edges = [[item.labels.index(a), item.labels.index(b)]
                 for a, b in targets[0]["edges"]]
        decoded = {"world": {"labels": list(item.labels), "name_indices": name_indices,
                             "edges": edges}}
        canonical_worlds.append(canonical_decoded_world(decoded, item))
    assert all(world == canonical_worlds[0] for world in canonical_worlds[1:])


def test_text_predictor_exposes_no_row_or_gold_parameter_and_forwards_tensors_only():
    seen = []

    class FakeModel:
        def eval(self):
            return self

        def __call__(self, tokens, pools):
            assert isinstance(tokens, torch.Tensor)
            assert isinstance(pools, torch.Tensor)
            seen.append((tokens.clone(), pools.clone()))
            return {
                "name": torch.zeros((1, 6, 2)), "edge": torch.zeros((1, 6, 6)),
                "anchor": torch.zeros((1, 6)), "focus": torch.zeros((1, 7)),
                "hops": torch.zeros((1, 4)), "direct": torch.zeros((1, 2)),
            }

    predictor = TextPredictor(FakeModel(), Arm.OPAQUE_LENGTH_PRESERVING, "cpu")
    assert list(inspect.signature(predictor).parameters) == ["text"]
    assert predictor(TEXT)["complete"]
    assert len(seen) == 1
    token_bytes = bytes(seen[0][0][0, 1:-1].tolist())
    assert all(value.encode() not in token_bytes for value in LABELS + ("春", "夏"))
