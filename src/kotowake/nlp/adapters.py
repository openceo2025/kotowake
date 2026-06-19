"""Tokenizer adapter interface for v2.

Existing Japanese tokenizers provide morphology.  KOTOWAKE adds logical
interpretation on top, so tokenizer choice must be swappable and measurable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MorphToken:
    surface: str
    normalized: str
    pos: str = ""
    pos_detail: str = ""
    start: int | None = None
    end: int | None = None


class TokenizerAdapter(Protocol):
    name: str

    def tokenize(self, text: str) -> list[MorphToken]:
        ...


class RegexTokenizerAdapter:
    """Dependency-free fallback for tests and bootstrapping.

    This is not a production Japanese tokenizer.  It only keeps common
    particles/operators visible enough for v2 scaffolding tests.
    """

    name = "regex"

    _operators = (
        "してはいけない",
        "とは限らない",
        "に違いない",
        "かもしれない",
        "例外として",
        "ではない",
        "ならば",
        "ただし",
    )
    _particles = ("から", "まで", "が", "を", "に", "で", "は", "も", "と", "へ")
    _punct = ("、", "。", "？", "?", "！")

    def tokenize(self, text: str) -> list[MorphToken]:
        tokens: list[MorphToken] = []
        i = 0
        while i < len(text):
            if text[i].isspace():
                i += 1
                continue
            surface = self._match_special(text, i)
            if surface is None:
                start = i
                i += 1
                while i < len(text) and not text[i].isspace() and self._match_special(text, i) is None:
                    i += 1
                surface = text[start:i]
                end = i
            else:
                start = i
                end = i + len(surface)
                i = end
            tokens.append(
                MorphToken(
                    surface=surface,
                    normalized=surface,
                    pos=_rough_pos(surface),
                    pos_detail="",
                    start=start,
                    end=end,
                )
            )
        return tokens

    def _match_special(self, text: str, offset: int) -> str | None:
        for surface in (*self._operators, *self._particles, *self._punct):
            if text.startswith(surface, offset):
                return surface
        return None


class FugashiTokenizerAdapter:
    name = "fugashi"

    def tokenize(self, text: str) -> list[MorphToken]:
        from .tokenizer import tokenize

        offset = 0
        out: list[MorphToken] = []
        for token in tokenize(text):
            start = text.find(token.surface, offset)
            if start < 0:
                start = None
                end = None
            else:
                end = start + len(token.surface)
                offset = end
            out.append(
                MorphToken(
                    surface=token.surface,
                    normalized=token.normalized,
                    pos=token.pos,
                    pos_detail=token.pos_detail,
                    start=start,
                    end=end,
                )
            )
        return out


class SudachiTokenizerAdapter:
    name = "sudachi"

    def __init__(self, mode: str = "C") -> None:
        self.mode = mode

    def tokenize(self, text: str) -> list[MorphToken]:
        try:
            from sudachipy import dictionary, tokenizer
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("sudachipy is not installed") from e

        mode_map = {
            "A": tokenizer.Tokenizer.SplitMode.A,
            "B": tokenizer.Tokenizer.SplitMode.B,
            "C": tokenizer.Tokenizer.SplitMode.C,
        }
        split_mode = mode_map.get(self.mode.upper(), tokenizer.Tokenizer.SplitMode.C)
        tok = dictionary.Dictionary().create()
        return [
            MorphToken(
                surface=m.surface(),
                normalized=m.normalized_form(),
                pos=m.part_of_speech()[0],
                pos_detail=m.part_of_speech()[1],
                start=m.begin(),
                end=m.end(),
            )
            for m in tok.tokenize(text, split_mode)
        ]


def get_tokenizer_adapter(name: str = "auto") -> TokenizerAdapter:
    normalized = name.lower()
    if normalized == "regex":
        return RegexTokenizerAdapter()
    if normalized == "fugashi":
        return FugashiTokenizerAdapter()
    if normalized == "sudachi":
        return SudachiTokenizerAdapter()
    if normalized != "auto":
        raise ValueError(f"unknown tokenizer adapter: {name}")

    try:
        import sudachipy  # noqa: F401

        return SudachiTokenizerAdapter()
    except ImportError:
        pass
    try:
        import fugashi  # noqa: F401

        return FugashiTokenizerAdapter()
    except ImportError:
        return RegexTokenizerAdapter()


def _rough_pos(surface: str) -> str:
    if surface in {"が", "を", "に", "で", "は", "も", "と", "へ", "から", "まで"}:
        return "助詞"
    if surface in {"。", "、", "？", "?", "！"}:
        return "補助記号"
    return "未分類"
