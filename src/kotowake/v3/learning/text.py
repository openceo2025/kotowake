"""Quote inventory and byte positions only: no relation or query extraction."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TextInput:
    tokens: tuple[int, ...]
    labels: tuple[str, ...]
    names: tuple[str, ...]
    positions: tuple[tuple[int, ...], ...]


def encode_text(text: str) -> TextInput:
    if type(text) is not str:
        raise TypeError("evaluation input must be text only")
    raw = text.encode("utf-8")
    if len(raw) + 2 > 2048:
        raise ValueError("input exceeds sealed byte budget")
    spans = list(re.finditer("『([^『』]+)』", text))
    if len(spans) < 8:
        raise ValueError("missing declared lexical inventory")
    names = tuple(m.group(1) for m in spans[:2])
    labels = tuple(sorted({m.group(1) for m in spans} - set(names)))
    if len(set(names)) != 2 or len(labels) != 6:
        raise ValueError("expected two names and six distinct entity labels")
    positions = []
    for value in labels + names:
        indices = []
        for match in spans:
            if match.group(1) == value:
                start = 1 + len(text[:match.start(1)].encode("utf-8"))
                indices.extend(range(start, start + len(value.encode("utf-8"))))
        positions.append(tuple(indices))
    return TextInput((257, *raw, 258), labels, names, tuple(positions))
