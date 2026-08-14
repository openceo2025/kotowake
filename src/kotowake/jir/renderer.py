"""推論結果 → 日本語IR応答のレンダラ。

人格は AGENTS.md §18 のとおり: 低文脈・明示的・論理優先。
不明は不明と言い、矛盾は矛盾として返し、不足前提を質問に変える。
流暢さのための装飾は加えない（CLAUDE.md §5）。
"""

from __future__ import annotations

from ..logic.engine import QueryResult
from ..logic.truth_values import TruthValue
from .schema import JirDocument


def render_query_result(result: QueryResult) -> str:
    lines: list[str] = []

    if result.value is TruthValue.UNKNOWN:
        lines.append("結論:")
        lines.append(f"  {result.atom} = 不明（未確定）")
        if result.missing:
            lines.append("")
            lines.append(f"判定に必要な未確定情報は{len(result.missing)}つ。")
            lines.append("")
            lines.append("不足前提:")
            for i, m in enumerate(result.missing, start=1):
                lines.append(f"  {i}. {m.atom} の真偽が不明（{m.via_rule} の条件）")
            lines.append("")
            lines.append("質問:")
            for i, m in enumerate(result.missing, start=1):
                lines.append(f"  {i}. {m.atom} は成り立つか？")
        else:
            lines.append("")
            lines.append(f"  {result.atom} の真偽は不明である。")
        if result.trace:
            lines.append("")
            lines.append("根拠:")
            for i, step in enumerate(result.trace, start=1):
                lines.append(f"  {i}. {step.describe()}")
        return "\n".join(lines)

    lines.append("結論:")
    lines.append(f"  {result.atom} = {result.value}")
    if result.value is TruthValue.CONTRADICTION:
        lines.append("  ※ 確定した主張同士が衝突している。優先関係の宣言が必要。")
    elif result.value is TruthValue.SUSPENDED:
        lines.append("  ※ 推定同士が衝突しているため判断を保留する。")
    if result.trace:
        lines.append("")
        lines.append("根拠:")
        for i, step in enumerate(result.trace, start=1):
            lines.append(f"  {i}. {step.describe()}")
    return "\n".join(lines)


def render_acknowledgement(doc: JirDocument) -> str:
    """質問を含まない入力への応答: 何を登録したかを明示的に返す。"""
    parts = []
    if doc.facts:
        parts.append(f"事実{len(doc.facts)}件")
    if doc.rules:
        parts.append(f"規則{len(doc.rules)}件")
    if doc.priorities:
        parts.append(f"優先宣言{len(doc.priorities)}件")
    if doc.quantified_queries:
        parts.append(f"量化質問{len(doc.quantified_queries)}件")
    if doc.focuses:
        parts.append(f"限定・焦点{len(doc.focuses)}件")
    if doc.closed_worlds:
        parts.append(f"閉世界宣言{len(doc.closed_worlds)}件")
    if not parts:
        return "登録: なし"
    return "登録: " + "、".join(parts)
