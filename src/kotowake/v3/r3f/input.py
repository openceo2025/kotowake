"""Occurrence-indexed quoted-argument inputs for the R3-F pilot."""
from dataclasses import dataclass
import re


CANDIDATE_KEYS = (
    ("Name", 0, 1),
    ("Name", 1, 0),
    ("Owns", 0, 1),
    ("Owns", 1, 0),
)
_QUOTED = re.compile(r"『([^『』]+)』")
_BOS, _EOS, _PAD = 257, 258, 256
_MAX_TOKENS = 2048


@dataclass(frozen=True)
class Quote:
    value: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    token_start: int
    token_end: int


@dataclass(frozen=True)
class EncodedInput:
    tokens: tuple[int, ...]
    whole_mask: tuple[bool, ...]
    quote_masks: tuple[tuple[bool, ...], tuple[bool, ...]]
    quotes: tuple[Quote, Quote]
    source_text: str
    model_text: str
    opaque: bool


def _quote_spans(text: str) -> list[tuple[str, int, int]]:
    if not isinstance(text, str) or "\n" in text or "\r" in text:
        raise ValueError("one single-line fact text required")
    matches = list(_QUOTED.finditer(text))
    if len(matches) != 2 or text.count("『") != 2 or text.count("』") != 2:
        raise ValueError("exactly two nonempty quoted occurrences required")
    values = [(m.group(1), m.start(1), m.end(1)) for m in matches]
    if values[0][0] == values[1][0]:
        raise ValueError("quoted values must be distinct")
    raw_tokens = len(text.encode("utf-8")) + 2
    if raw_tokens > _MAX_TOKENS:
        raise ValueError("original input exceeds 2048 tokens")
    return values


def encode(text: str, *, opaque: bool = False) -> EncodedInput:
    """Build token and occurrence masks; no sorting by quote value is used."""
    spans = _quote_spans(text)
    raw = text.encode("utf-8")
    output = bytearray()
    mapped: list[tuple[str, int, int, int, int]] = []
    cursor = 0
    for value, char_start, char_end in spans:
        source_start = len(text[:char_start].encode("utf-8"))
        source_end = len(text[:char_end].encode("utf-8"))
        output.extend(raw[cursor:source_start])
        token_start = 1 + len(output)
        if opaque:
            output.extend(b"_")
        else:
            output.extend(raw[source_start:source_end])
        token_end = 1 + len(output)
        mapped.append((value, char_start, char_end, token_start, token_end))
        cursor = source_end
    output.extend(raw[cursor:])
    if len(output) + 2 > _MAX_TOKENS:
        raise ValueError("model input exceeds 2048 tokens")
    model_text = output.decode("utf-8")
    tokens = (_BOS, *output, _EOS)
    whole = [False] * len(tokens)
    whole[1:-1] = [True] * (len(tokens) - 2)
    masks = [[False] * len(tokens) for _ in range(2)]
    quotes = []
    for occurrence, (value, char_start, char_end, token_start, token_end) in enumerate(mapped):
        if token_start >= token_end:
            raise ValueError("empty quote mask")
        masks[occurrence][token_start:token_end] = [True] * (token_end - token_start)
        source_start = len(text[:char_start].encode("utf-8"))
        source_end = len(text[:char_end].encode("utf-8"))
        quotes.append(Quote(value, char_start, char_end, source_start, source_end,
                            token_start, token_end))
    return EncodedInput(tuple(tokens), tuple(whole),
                        (tuple(masks[0]), tuple(masks[1])), tuple(quotes),
                        text, model_text, opaque)


def gold_key(gold: list | tuple, encoded: EncodedInput) -> tuple[str, int, int]:
    """Map a value-based E gold fact to left-to-right occurrence pointers."""
    if not isinstance(gold, (list, tuple)) or len(gold) != 3:
        raise ValueError("malformed gold fact")
    predicate, arg1, arg2 = gold
    by_value = {}
    for index, quote in enumerate(encoded.quotes):
        if quote.value in by_value:
            raise ValueError("quoted values are ambiguous")
        by_value[quote.value] = index
    if arg1 not in by_value or arg2 not in by_value or arg1 == arg2:
        raise ValueError("gold arguments do not map uniquely to quote occurrences")
    key = (predicate, by_value[arg1], by_value[arg2])
    if key not in CANDIDATE_KEYS:
        raise ValueError("gold fact is outside the candidate contract")
    return key


def restore(key: tuple[str, int, int], encoded: EncodedInput) -> tuple[str, str, str]:
    if key not in CANDIDATE_KEYS:
        raise ValueError("invalid candidate pointer")
    predicate, first, second = key
    return predicate, encoded.quotes[first].value, encoded.quotes[second].value


def rename_quotes(text: str, replacements: tuple[str, str]) -> str:
    """Replace the two quote interiors by occurrence, leaving outside bytes intact."""
    spans = _quote_spans(text)
    if len(replacements) != 2 or not all(isinstance(v, str) and v for v in replacements):
        raise ValueError("two nonempty replacement values required")
    if replacements[0] == replacements[1]:
        raise ValueError("replacement values must be distinct")
    result = text
    for (_, start, end), replacement in reversed(list(zip(spans, replacements))):
        result = result[:start] + replacement + result[end:]
    _quote_spans(result)
    return result


def tensors(encoded_rows, device):
    """Convert prevalidated EncodedInput rows to the R3-E model's tensor API."""
    import torch

    if not encoded_rows:
        raise ValueError("empty batch")
    length = max(len(row.tokens) for row in encoded_rows)
    tokens = torch.full((len(encoded_rows), length), _PAD, dtype=torch.long, device=device)
    whole = torch.zeros((len(encoded_rows), length), dtype=torch.bool, device=device)
    quotes = torch.zeros((len(encoded_rows), 2, length), dtype=torch.bool, device=device)
    for index, row in enumerate(encoded_rows):
        tokens[index, :len(row.tokens)] = torch.tensor(row.tokens, dtype=torch.long, device=device)
        whole[index, :len(row.whole_mask)] = torch.tensor(row.whole_mask, dtype=torch.bool, device=device)
        for occurrence in range(2):
            quotes[index, occurrence, :len(row.quote_masks[occurrence])] = torch.tensor(
                row.quote_masks[occurrence], dtype=torch.bool, device=device)
    return tokens, whole, quotes
