"""R3-I byte-level input arms with explicit semantic slot identity."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from ..learning.text import TextInput, encode_text


class Arm(str, Enum):
    LEGACY_RAW_SORTED = "LEGACY_RAW_SORTED"
    RAW_FIRST_SEEN = "RAW_FIRST_SEEN"
    OPAQUE_LENGTH_PRESERVING = "OPAQUE_LENGTH_PRESERVING"
    OPAQUE_SHORT = "OPAQUE_SHORT"


ARMS = tuple(Arm)
MAX_TOKENS = 2048
_QUOTE = re.compile("『([^『』]+)』")


@dataclass(frozen=True)
class Quote:
    value: str
    start: int
    end: int


@dataclass(frozen=True)
class EncodedInput:
    """Model tensors plus the post-forward slot-to-surface decoding map."""

    text_input: TextInput
    arm: Arm
    original_values: tuple[str, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        return self.text_input.labels

    @property
    def names(self) -> tuple[str, ...]:
        return self.text_input.names


def _quotes(text: str) -> tuple[Quote, ...]:
    matches = tuple(_QUOTE.finditer(text))
    result = []
    for match in matches:
        # Byte offsets refer to the original, validated UTF-8 input.
        start = len(text[:match.start(1)].encode("utf-8"))
        end = len(text[:match.end(1)].encode("utf-8"))
        result.append(Quote(match.group(1), start, end))
    return tuple(result)


def _validate_inventory(text: str) -> tuple[Quote, ...]:
    if type(text) is not str:
        raise TypeError("evaluation input must be text only")
    raw = text.encode("utf-8")
    if len(raw) + 2 > MAX_TOKENS:
        raise ValueError("input exceeds sealed byte budget")
    quotes = _quotes(text)
    if len(quotes) < 8:
        raise ValueError("missing declared lexical inventory")
    names = (quotes[0].value, quotes[1].value)
    if names[0] == names[1]:
        raise ValueError("declared names must be distinct")
    labels = tuple(dict.fromkeys(q.value for q in quotes if q.value not in names))
    if len(labels) != 6:
        raise ValueError("expected two names and six distinct entity labels")
    if any(not value for value in names + labels):
        raise ValueError("inventory values must be nonempty")
    return quotes


def _positions_and_bytes(raw: bytes, quotes: tuple[Quote, ...], arm: Arm,
                          slot_values: tuple[str, ...]) -> tuple[bytes, tuple[tuple[int, ...], ...]]:
    if arm not in (Arm.RAW_FIRST_SEEN, Arm.OPAQUE_LENGTH_PRESERVING, Arm.OPAQUE_SHORT):
        raise ValueError("arm does not use first-seen encoding")
    opaque = arm in (Arm.OPAQUE_LENGTH_PRESERVING, Arm.OPAQUE_SHORT)
    preserve_length = arm == Arm.OPAQUE_LENGTH_PRESERVING
    out = bytearray()
    positions: dict[str, list[int]] = {value: [] for value in slot_values}
    cursor = 0
    for quote in quotes:
        if quote.start < cursor or quote.end < quote.start:
            raise ValueError("overlapping or invalid quote span")
        out.extend(raw[cursor:quote.start])
        start = len(out)
        if opaque:
            span_length = quote.end - quote.start
            out.extend(b"_" * span_length if preserve_length else b"_")
        else:
            out.extend(raw[quote.start:quote.end])
        end = len(out)
        positions[quote.value].extend(range(start + 1, end + 1))
        cursor = quote.end
    out.extend(raw[cursor:])
    token_bytes = bytes(out)
    if len(token_bytes) + 2 > MAX_TOKENS:
        raise ValueError("input exceeds sealed byte budget")
    pools = tuple(tuple(positions[value]) for value in slot_values)
    if any(not pool for pool in pools):
        raise ValueError("every declared slot must have a quoted occurrence")
    return token_bytes, pools


def encode_for_arm(text: str, arm: Arm | str) -> EncodedInput:
    """Encode one text string; world/query/gold metadata is not accepted."""
    try:
        arm = Arm(arm)
    except ValueError as exc:
        raise ValueError("unknown R3-I input arm") from exc
    if arm == Arm.LEGACY_RAW_SORTED:
        item = encode_text(text)
        return EncodedInput(item, arm, item.labels + item.names)

    quotes = _validate_inventory(text)
    names = (quotes[0].value, quotes[1].value)
    labels = tuple(dict.fromkeys(q.value for q in quotes if q.value not in names))
    slot_values = labels + names
    raw = text.encode("utf-8")
    transformed, positions = _positions_and_bytes(raw, quotes, arm, slot_values)
    tokens = (257, *transformed, 258)
    return EncodedInput(TextInput(tokens, labels, names, positions), arm, slot_values)


def canonical_target(row: dict, encoded: EncodedInput) -> dict:
    """Return supervised targets keyed by semantic entity IDs, never slot IDs."""
    entities = row["world"]["entities"]
    ids_by_label = {entity["label"]: entity["id"] for entity in entities}
    if len(ids_by_label) != len(entities) or set(ids_by_label) != set(encoded.labels):
        raise ValueError("row entity labels do not match the text inventory")
    id_by_slot = tuple(ids_by_label[label] for label in encoded.labels)
    name_targets = {}
    for entity in entities:
        if entity["name"] not in encoded.names:
            raise ValueError("row name is outside the declared text inventory")
        name_targets[entity["id"]] = entity["name"]
    edges = {tuple(edge) for edge in row["world"]["edges"]}
    query = row["query"]
    focus = query.get("focus")
    label_by_id = {entity["id"]: entity["label"] for entity in entities}
    edges_by_label = {
        (label_by_id[owner], label_by_id[owned]) for owner, owned in edges
    }
    return {
        "names_by_id": name_targets,
        "edges_by_id": edges,
        "label_by_id": label_by_id,
        "edges_by_label": edges_by_label,
        "anchor_id": query["anchor"],
        "focus_id": focus,
        "hops": query["hops"],
        "gold_names": tuple(row["gold"]["names"]),
        "gold_probabilities": tuple(tuple(v) for v in row["gold"]["probabilities"]),
        "id_by_slot": id_by_slot,
    }


def target_for_model(row: dict, encoded: EncodedInput) -> dict:
    """Recompute all slot-indexed targets for this arm from semantic labels."""
    from ..learning.model import training_target

    canonical = canonical_target(row, encoded)
    target = training_target(row, encoded.text_input)
    # Round-trip every model-facing index back to the canonical entity identity.
    for slot, entity_id in enumerate(canonical["id_by_slot"]):
        if encoded.names[target["name"][slot]] != canonical["names_by_id"][entity_id]:
            raise ValueError("name target slot does not preserve entity identity")
    if encoded.labels[target["anchor"]] != canonical["label_by_id"][canonical["anchor_id"]]:
        raise ValueError("anchor slot does not preserve entity identity")
    if target["focus"]:
        focus_label = encoded.labels[target["focus"] - 1]
        if focus_label != canonical["label_by_id"][canonical["focus_id"]]:
            raise ValueError("focus slot does not preserve entity identity")
    mapped_edges = {
        (encoded.labels[left], encoded.labels[right])
        for left, row_values in enumerate(target["edge"])
        for right, value in enumerate(row_values) if value
    }
    expected_edges = canonical["edges_by_label"]
    if mapped_edges != expected_edges:
        raise ValueError("edge target slots do not preserve entity identity")
    expected_direct = [0.0, 0.0]
    for name, (numerator, denominator) in zip(canonical["gold_names"],
                                               canonical["gold_probabilities"]):
        expected_direct[encoded.names.index(name)] = numerator / denominator
    if target["direct"] != expected_direct:
        raise ValueError("direct-answer target slot does not preserve name identity")
    return target


def canonical_decoded_world(output: dict, encoded: EncodedInput) -> dict | None:
    """Map decoded arm-specific slot indices back to semantic labels/names."""
    world = output.get("world")
    if world is None:
        return None
    if tuple(world.get("labels", ())) != encoded.labels:
        raise ValueError("decoded world labels differ from the input slot map")
    name_indices = world["name_indices"]
    edges = world["edges"]
    return {
        "names_by_label": {encoded.labels[i]: encoded.names[name_indices[i]]
                           for i in range(len(encoded.labels))},
        "edges_by_label": {(encoded.labels[left], encoded.labels[right])
                           for left, right in edges},
    }
