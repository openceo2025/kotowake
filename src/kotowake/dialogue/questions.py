"""User-facing question generation from logical uncertainty.

Dialogue in KOTOWAKE is driven by explicit gaps:

- parser holes: omitted Japanese arguments such as missing subject/object
- logic missing premises: rule conditions whose truth is unknown

This module keeps those questions deterministic and inspectable instead of
delegating clarification wording to a model.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from ..logic.engine import MissingPremise, QueryResult
from ..logic.truth_values import TruthValue
from ..nlp.holes import HoleProposal

if TYPE_CHECKING:  # pragma: no cover - 型のためだけの参照
    from ..logic.inquiry import InquiryPlan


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


def render_prioritised_missing_premise_questions(plan: "InquiryPlan") -> str:
    """情報利得順に並べた不足前提を質問にする（roadmap-v3 G5）。

    `render_missing_premise_questions` の発見順版と違い、
    「まずこれを聞くべき」という順序とその理由を明示する。
    集合の中身は同じで、順序と理由書きだけが加わる。
    """
    if not plan.scores:
        return ""

    lines = [
        f"判定に必要な未確定情報は{plan.dimension}つ。",
        "",
        "最も効く問いから順に:",
    ]
    for index, score in enumerate(plan.scores, start=1):
        lines.append(f"  {index}. {score.atom} は成り立つか？")
        lines.append(f"     理由: {score.reason()}")
    first = plan.first
    if first is not None and first.decisive:
        lines.append("")
        lines.append(f"まず {first.atom} を確認すれば、真偽どちらでも結論が定まる。")
    return "\n".join(lines)


def render_contradiction_clarification(result: QueryResult) -> str:
    """Render a contradiction as a clarification request.

    The logic engine has already detected the contradiction.  The dialogue layer
    asks for the missing policy decision: priority, correction, or retraction.
    """
    if result.value is not TruthValue.CONTRADICTION:
        return ""

    competing = _competing_claims(result)
    lines = [
        "確認が必要:",
        f"  {result.atom} について確定主張が衝突している。",
    ]
    if competing:
        lines.append("")
        lines.append("競合している主張:")
        for index, (source_id, source_kind, value) in enumerate(competing, start=1):
            lines.append(
                f"  {index}. {source_id}（{source_kind}）: {result.atom} = {value}"
            )
    lines.append("")
    lines.append("質問:")
    lines.append("  1. どの主張を優先するか？")
    lines.append("  2. どの事実または規則を修正・撤回するか？")
    lines.append("")
    lines.append("入力例:")
    lines.append("  優先: R2 > R1")
    return "\n".join(lines)


def _competing_claims(result: QueryResult) -> tuple[tuple[str, str, TruthValue], ...]:
    claims: list[tuple[str, str, TruthValue]] = []
    for step in result.trace:
        if step.atom != result.atom:
            continue
        competing = getattr(step, "competing", ())
        if competing:
            claims.extend(competing)
    return tuple(dict.fromkeys(claims))
