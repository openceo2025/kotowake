"""Structured candidate-response parsing (P4-090A).

生成器は「候補のリスト」を構造化 JSON で返す。1レコード = 1候補であり、
`k` は候補の個数であって応答バンドルの個数ではない。

```text
- paraphrase に CR / LF を含む候補は不正（分割せず落とす）
- 正規化後に重複する候補は落とす
- 空、および原文と同一の候補は落とす
- 構造化出力が壊れていれば fail closed。暗黙に受理しない。
```

legacy の行指向応答も扱えるが、それは **各行を個別に判定し直すため** であって、
既存の accepted バンドルを行に割って昇格させるためではない。旧 judge は
バンドル全体を見て判定しており、行ごとの証拠を持っていない（AGENTS.md §19.4A）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .provenance import normalize_text

_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)

# 応答 JSON で候補リストが入りうるキー。順に探す。
_LIST_KEYS = ("paraphrases", "candidates", "results", "outputs")


@dataclass(frozen=True)
class CandidateText:
    """1個の候補文。index は応答内での位置（0始まり）。"""

    text: str
    index: int


@dataclass(frozen=True)
class ParsedResponse:
    candidates: tuple[CandidateText, ...] = ()
    malformed: bool = False
    error: str = ""
    dropped: tuple[tuple[str, str], ...] = ()  # (候補文, 落とした理由)

    @property
    def ok(self) -> bool:
        return not self.malformed

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "candidates": [
                {"text": c.text, "index": c.index} for c in self.candidates
            ],
            "malformed": self.malformed,
            "error": self.error,
            "dropped": [list(item) for item in self.dropped],
        }


def _extract_json(raw: str) -> Any:
    """生応答から JSON を取り出す。markdown フェンスにも対応する。"""
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = _FENCE.search(text)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass
    raise ValueError("structured output is not valid JSON")


def _candidate_list(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in _LIST_KEYS:
            if key in payload and isinstance(payload[key], list):
                return payload[key]
        raise ValueError(
            f"structured output has no candidate list (expected one of {_LIST_KEYS})"
        )
    raise ValueError(f"structured output is {type(payload).__name__}, expected list/object")


def _coerce_text(item: Any) -> str:
    """候補要素を文字列にする。`{"paraphrase": "..."}` 形式も受ける。"""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("paraphrase", "text", "output"):
            value = item.get(key)
            if isinstance(value, str):
                return value
    raise ValueError(f"candidate item is not a string: {type(item).__name__}")


def _collect(
    texts: list[str],
    original: str,
) -> tuple[tuple[CandidateText, ...], tuple[tuple[str, str], ...]]:
    """候補文列を検査・重複排除して確定させる。

    落とす条件（すべて決定的・LLM 非依存）:
      - 空
      - CR / LF を含む（新スキーマでは不正。分割はしない）
      - 正規化後に原文と同一
      - 正規化後に既出候補と同一
    """
    accepted: list[CandidateText] = []
    dropped: list[tuple[str, str]] = []
    seen: set[str] = set()
    normalized_original = normalize_text(original)

    for text in texts:
        stripped = text.strip()
        if not stripped:
            dropped.append((text, "empty"))
            continue
        if "\n" in stripped or "\r" in stripped:
            dropped.append((stripped, "contains_newline"))
            continue
        normalized = normalize_text(stripped)
        if normalized == normalized_original:
            dropped.append((stripped, "equals_original"))
            continue
        if normalized in seen:
            dropped.append((stripped, "duplicate"))
            continue
        seen.add(normalized)
        accepted.append(CandidateText(stripped, len(accepted)))

    return tuple(accepted), tuple(dropped)


def parse_structured_response(raw: str, *, original: str) -> ParsedResponse:
    """構造化応答をパースして候補ごとに分ける。

    壊れた出力は fail closed する。candidates は空になり `malformed=True` が立つ。
    呼び出し側はこれを記録しなければならず、暗黙に受理してはならない。
    """
    try:
        payload = _extract_json(raw)
        items = _candidate_list(payload)
    except ValueError as e:
        return ParsedResponse(malformed=True, error=str(e))

    texts: list[str] = []
    dropped: list[tuple[str, str]] = []
    for item in items:
        try:
            texts.append(_coerce_text(item))
        except ValueError as e:
            dropped.append((repr(item)[:120], str(e)))

    candidates, collect_dropped = _collect(texts, original)
    return ParsedResponse(
        candidates=candidates,
        malformed=False,
        dropped=tuple(dropped) + collect_dropped,
    )


def parse_legacy_bundle(raw: str, *, original: str) -> ParsedResponse:
    """legacy の行指向応答を、行ごとの独立候補に分割する。

    各行は個別に判定し直される前提であり、この関数の出力を直接 train へ
    昇格させてはならない（AGENTS.md §19.4A）。行の書式（箇条書き記号など）は
    改変しない。前後の空白のみ落とす。
    """
    lines = [line for line in raw.replace("\r\n", "\n").split("\n")]
    candidates, dropped = _collect(lines, original)
    return ParsedResponse(candidates=candidates, malformed=False, dropped=dropped)
