"""Text-only R3-J input: every quoted value becomes one slot token with identity.

The lexical preprocessing is the one R3 and R3-I already use: quote boundaries
and exact string equality of quoted values. No relation, role, depth or query
content is extracted by rule. The surface of a quoted value never reaches the
model, so unseen names and labels cannot be memorised or missed.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


PAD, BOS, EOS, SLOT, UNK = 256, 257, 258, 259, 260
FIRST_CHARACTER_ID = 261
MAX_TOKENS = 2048
ENTITY_SLOTS, NAME_SLOTS = 6, 2
_QUOTE = re.compile("『([^『』]+)』")


@dataclass(frozen=True)
class SlotInput:
    """Tokens plus, per position, -1 or the first-seen slot of a quoted value.

    Slots 0..5 are entity labels in first-seen order and slots 6..7 are the two
    declared names. ``labels``/``names`` only map decoded slots back to text.
    """

    tokens: tuple[int, ...]
    slots: tuple[int, ...]
    labels: tuple[str, ...]
    names: tuple[str, ...]
    unknown_tokens: int


class Tokenizer:
    """UTF-8 bytes, or characters from a vocabulary fixed on training text."""

    def __init__(self, kind: str, characters: tuple[str, ...] = ()):
        if kind not in ("bytes", "chars"):
            raise ValueError("tokenizer kind must be 'bytes' or 'chars'")
        if kind == "bytes" and characters:
            raise ValueError("the byte tokenizer has no character vocabulary")
        if len(set(characters)) != len(characters) or any(len(c) != 1 for c in characters):
            raise ValueError("character vocabulary must hold distinct single characters")
        self.kind = kind
        self.characters = tuple(characters)
        self._ids = {c: FIRST_CHARACTER_ID + i for i, c in enumerate(self.characters)}

    @classmethod
    def fit(cls, kind: str, texts) -> "Tokenizer":
        """Collect unquoted characters only; quoted surfaces are never embedded."""
        if kind == "bytes":
            return cls(kind)
        seen = set()
        for text in texts:
            cursor = 0
            for match in _QUOTE.finditer(text):
                seen.update(text[cursor:match.start(1)])
                cursor = match.end(1)
            seen.update(text[cursor:])
        return cls(kind, tuple(sorted(seen)))

    @property
    def vocabulary_size(self) -> int:
        return FIRST_CHARACTER_ID + len(self.characters)

    def encode(self, segment: str) -> tuple[list[int], int]:
        """Return token ids and how many of them fell back to ``UNK``."""
        if self.kind == "bytes":
            return list(segment.encode("utf-8")), 0
        ids = [self._ids.get(c, UNK) for c in segment]
        return ids, sum(i == UNK for i in ids)

    def to_json(self) -> dict:
        return {"kind": self.kind, "characters": "".join(self.characters)}

    @classmethod
    def from_json(cls, value: dict) -> "Tokenizer":
        return cls(value["kind"], tuple(value["characters"]))


def encode_slots(text: str, tokenizer: Tokenizer) -> SlotInput:
    """Encode one text string. World, query and gold metadata are not accepted."""
    if type(text) is not str:
        raise TypeError("evaluation input must be text only")
    quotes = list(_QUOTE.finditer(text))
    if len(quotes) < ENTITY_SLOTS + NAME_SLOTS:
        raise ValueError("missing declared lexical inventory")
    names = (quotes[0].group(1), quotes[1].group(1))
    if names[0] == names[1]:
        raise ValueError("declared names must be distinct")
    labels = tuple(dict.fromkeys(q.group(1) for q in quotes if q.group(1) not in names))
    if len(labels) != ENTITY_SLOTS:
        raise ValueError("expected two names and six distinct entity labels")
    slot_of = {value: index for index, value in enumerate(labels + names)}
    tokens, slots, unknown = [BOS], [-1], 0

    def plain(segment: str) -> None:
        nonlocal unknown
        ids, missing = tokenizer.encode(segment)
        tokens.extend(ids)
        slots.extend([-1] * len(ids))
        unknown += missing

    cursor = 0
    for match in quotes:
        plain(text[cursor:match.start(1)])
        tokens.append(SLOT)
        slots.append(slot_of[match.group(1)])
        cursor = match.end(1)
    plain(text[cursor:])
    tokens.append(EOS)
    slots.append(-1)
    if len(tokens) > MAX_TOKENS:
        raise ValueError("input exceeds the position budget")
    return SlotInput(tuple(tokens), tuple(slots), labels, names, unknown)


__all__ = ["BOS", "ENTITY_SLOTS", "EOS", "MAX_TOKENS", "NAME_SLOTS", "PAD", "SLOT", "UNK",
           "SlotInput", "Tokenizer", "encode_slots"]
