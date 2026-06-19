"""User-facing question generation from logical uncertainty.

Dialogue in KOTOWAKE is driven by explicit gaps:

- parser holes: omitted Japanese arguments such as missing subject/object
- logic missing premises: rule conditions whose truth is unknown

This module keeps those questions deterministic and inspectable instead of
delegating clarification wording to a model.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..logic.engine import MissingPremise
from ..nlp.holes import HoleProposal


def render_hole_questions(holes: Iterable[HoleProposal]) -> str:
    """Render omitted-argument holes as concise clarification questions."""
    items = list(holes)
    if not items:
        return ""

    lines = [
        "結論:",
        "  自然文をJIRへ変換したが、省略された項がある。",
        "",
        f"確認が必要な項は{len(items)}つ。",
        "",
        "質問:",
    ]
    for index, hole in enumerate(items, start=1):
        lines.append(f"  {index}. {hole.predicate} の {hole.role} は何か？")
        lines.append(f"     対象文: {hole.statement_id}")
        lines.append(f"     理由: {hole.reason}")
        if hole.candidates:
            lines.append(f"     候補: {', '.join(hole.candidates)}")
    return "\n".join(lines)


def render_missing_premise_questions(missing: Iterable[MissingPremise]) -> str:
    """Render logic missing premises as yes/no questions."""
    items = list(missing)
    if not items:
        return ""

    lines = [
        f"判定に必要な未確定情報は{len(items)}つ。",
        "",
        "不足前提:",
    ]
    for index, premise in enumerate(items, start=1):
        lines.append(
            f"  {index}. {premise.atom} の真偽が不明（{premise.via_rule} の条件）"
        )
    lines.append("")
    lines.append("質問:")
    for index, premise in enumerate(items, start=1):
        lines.append(f"  {index}. {premise.atom} は成り立つか？")
    return "\n".join(lines)
