"""7値真理値の正準定義。

ブール2値では「とは限らない」「かもしれない」を表現できない（AGENTS.md §8）。
否定表・併合表は CLAUDE.md §4 が正準定義。変更するときは必ず両方を更新すること。

「とは限らない」を否定に潰すこと、推定を確定に格上げすることは
このプロジェクトで最重度のバグとして扱う。
"""

from __future__ import annotations

from enum import Enum


class TruthValue(str, Enum):
    TRUE = "真"
    FALSE = "偽"
    PRESUMED_TRUE = "推定真"
    PRESUMED_FALSE = "推定偽"
    UNKNOWN = "不明"
    SUSPENDED = "保留"
    CONTRADICTION = "矛盾"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def from_text(cls, text: str) -> "TruthValue":
        for v in cls:
            if v.value == text:
                return v
        raise ValueError(f"未知の真理値: {text!r}")


# 値の分類
DEFINITE = frozenset({TruthValue.TRUE, TruthValue.FALSE})
PRESUMED = frozenset({TruthValue.PRESUMED_TRUE, TruthValue.PRESUMED_FALSE})
POSITIVE = frozenset({TruthValue.TRUE, TruthValue.PRESUMED_TRUE})
NEGATIVE = frozenset({TruthValue.FALSE, TruthValue.PRESUMED_FALSE})

_NEGATION = {
    TruthValue.TRUE: TruthValue.FALSE,
    TruthValue.FALSE: TruthValue.TRUE,
    TruthValue.PRESUMED_TRUE: TruthValue.PRESUMED_FALSE,
    TruthValue.PRESUMED_FALSE: TruthValue.PRESUMED_TRUE,
    TruthValue.UNKNOWN: TruthValue.UNKNOWN,
    TruthValue.SUSPENDED: TruthValue.SUSPENDED,
    TruthValue.CONTRADICTION: TruthValue.CONTRADICTION,
}


def negate(v: TruthValue) -> TruthValue:
    """否定表（CLAUDE.md §4）。「不明の否定は不明」が要。"""
    return _NEGATION[v]


def strength(v: TruthValue) -> int:
    """知識の確定度。不明・保留・矛盾=0 < 推定=1 < 確定=2。"""
    if v in DEFINITE:
        return 2
    if v in PRESUMED:
        return 1
    return 0


def weaken(v: TruthValue) -> TruthValue:
    """確定値を推定値へ弱める。推定条件から発火した規則の結論に適用する。"""
    if v is TruthValue.TRUE:
        return TruthValue.PRESUMED_TRUE
    if v is TruthValue.FALSE:
        return TruthValue.PRESUMED_FALSE
    return v


def merge(a: TruthValue, b: TruthValue) -> TruthValue:
    """併合表（CLAUDE.md §4）。優先度で解決できなかった複数主張にのみ適用する。可換。

    確定同士の衝突は 矛盾、推定同士の衝突は 保留。
    弱い証拠の衝突を矛盾に格上げしないことが日本語の様相を保つ要点。
    """
    if a is b:
        return a
    c, u, s = TruthValue.CONTRADICTION, TruthValue.UNKNOWN, TruthValue.SUSPENDED
    if c in (a, b):
        return c  # 矛盾は吸収元
    if a is u:
        return b  # 不明は単位元
    if b is u:
        return a
    if a in DEFINITE and b in DEFINITE:
        return c  # 真 ⊕ 偽
    if a in DEFINITE:
        return a  # 確定は推定・保留を吸収
    if b in DEFINITE:
        return b
    if a in PRESUMED and b in PRESUMED:
        return s  # 推定真 ⊕ 推定偽
    return s  # 推定 ⊕ 保留
