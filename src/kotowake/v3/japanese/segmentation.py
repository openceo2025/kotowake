"""Deterministic closed-class segmentation with code-point spans.

Segmentation is longest match, left to right, over the pinned M3-C lexicon. No
morphological analyzer is used and no runtime dependency is added: the whole
corpus vocabulary is fixed by the card, so an unmatched character is a typed
failure rather than a guess.

Offsets are Python code-point positions, half-open, so they can be handed to
``SourceSpan`` unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from kotowake.v3.core.types import Polarity

from kotowake.v3.japanese.registry import (
    ANAPHOR,
    CONSTANT_NAMES,
    INTERROGATIVES,
    LINK,
    PARTICLE_ROLES,
    PREDICATE_FORMS,
    QUESTION_MARKER,
)


class JapaneseEnumerationError(ValueError):
    """Base typed failure of the M3-C Japanese boundary."""


class SegmentationError(JapaneseEnumerationError):
    """Raised when the utterance leaves the pinned closed-class lexicon."""


class StructureError(JapaneseEnumerationError):
    """Raised when segmented tokens admit no valid clause structure."""


class TokenKind(Enum):
    """The closed set of token kinds the lexicon can produce."""

    ANAPHOR = "anaphor"
    INTERROGATIVE = "interrogative"
    LINK = "link"
    NOUN = "noun"
    PARTICLE = "particle"
    PREDICATE = "predicate"
    QUESTION = "question"


@dataclass(frozen=True, slots=True)
class Token:
    """One lexicon match and the half-open code-point span it covers."""

    kind: TokenKind
    surface: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TokenKind):
            raise TypeError("token kind must be TokenKind")
        if type(self.surface) is not str:
            raise TypeError("token surface must be a built-in str")
        if type(self.start) is not int or type(self.end) is not int:
            raise TypeError("token offsets must be built-in non-boolean ints")
        if self.start < 0 or self.end <= self.start:
            raise SegmentationError("token span must be a non-empty half-open interval")
        if len(self.surface) != self.end - self.start:
            raise SegmentationError("token span must match its surface length")


def _lexicon() -> dict[str, TokenKind]:
    table: dict[str, TokenKind] = {}
    for name in CONSTANT_NAMES:
        table[name] = TokenKind.NOUN
    for name in INTERROGATIVES:
        table[name] = TokenKind.INTERROGATIVE
    for particle in PARTICLE_ROLES:
        table[particle] = TokenKind.PARTICLE
    for surface in PREDICATE_FORMS:
        table[surface] = TokenKind.PREDICATE
    table[LINK] = TokenKind.LINK
    table[ANAPHOR] = TokenKind.ANAPHOR
    table[QUESTION_MARKER] = TokenKind.QUESTION
    return table


LEXICON: dict[str, TokenKind] = _lexicon()
MAXIMUM_SURFACE_LENGTH: int = max(len(surface) for surface in LEXICON)


def segment(utterance: str) -> tuple[Token, ...]:
    """Segment one utterance into pinned tokens, or fail closed."""
    if type(utterance) is not str:
        raise TypeError("utterance must be a built-in str")
    if not utterance.strip():
        raise SegmentationError("utterance requires at least one non-whitespace character")
    tokens: list[Token] = []
    position = 0
    length = len(utterance)
    while position < length:
        matched: tuple[str, TokenKind] | None = None
        limit = min(MAXIMUM_SURFACE_LENGTH, length - position)
        for size in range(limit, 0, -1):
            candidate = utterance[position : position + size]
            kind = LEXICON.get(candidate)
            if kind is not None:
                matched = (candidate, kind)
                break
        if matched is None:
            raise SegmentationError(
                f"no pinned lexicon entry starts at code point {position} of the utterance"
            )
        surface, kind = matched
        tokens.append(Token(kind, surface, position, position + len(surface)))
        position += len(surface)
    return tuple(tokens)


def predicate_of(token: Token) -> tuple[str, Polarity]:
    """The typed predicate and polarity a predicate token stands for."""
    if token.kind is not TokenKind.PREDICATE:
        raise StructureError("token is not a predicate form")
    return PREDICATE_FORMS[token.surface]
