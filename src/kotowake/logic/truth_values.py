"""7値真理値の正準定義と、その bilattice（2次元ベクトル）表現。

ブール2値では「とは限らない」「かもしれない」を表現できない（AGENTS.md §8）。
否定表・併合表は CLAUDE.md §4 が正準定義。変更するときは必ず両方を更新すること。

「とは限らない」を否定に潰すこと、推定を確定に格上げすることは
このプロジェクトで最重度のバグとして扱う。

## bilattice 表現（G0 / docs/roadmap-v3.md §1）

7値は Belnap の bilattice、すなわち
`(真と言われた度, 偽と言われた度)` の2次元ベクトルとして表現できる。

```text
真=(2,0)  偽=(0,2)  推定真=(1,0)  推定偽=(0,1)
不明=(0,0)  保留=(1,1)  矛盾=(2,2)

否定  = 座標交換（反射行列 [[0,1],[1,0]]）
併合 ⊕ = 座標ごとの max
強度   = |真座標 - 偽座標|
```

座標は 0=言及なし / 1=推定 / 2=確定 の整数尺度を使う。roadmap 中の
(0, 0.5, 1) 表記の2倍であり、数学的には同一。浮動小数の等価判定を
避けるため実装では整数を採る。

この表現は手書きの否定表・併合表を **全行再現する**（tests/test_truth_values.py
の網羅テストで固定）。G0 は表現の変更のみであり、結論を1つも変えない。

### 併合が7値より多くの情報を持つ点

座標ごと max は、7値の格子点に載らない点を作ることがある。

```text
真 ⊕ 推定偽 = max((2,0), (0,1)) = (2,1)
```

CLAUDE.md §4 はこの行を「真（ただし証明列に緊張を記録）」と定めている。
2次元表現では、その緊張が第2座標の値 1 として **保持される**。
`Evidence.hidden_tension` がこれを返し、Trace に記録される。
7値へ畳む（collapse）と 真 になり、従来の結論と一致する。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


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

# 座標の尺度
NO_CLAIM = 0
PRESUMED_LEVEL = 1
DEFINITE_LEVEL = 2


@dataclass(frozen=True, order=True)
class Evidence:
    """bilattice 上の一点。`(真と言われた度, 偽と言われた度)`。

    座標は 0（言及なし） / 1（推定） / 2（確定）。
    7値はこの格子の7点に対応し、併合の途中では格子外の点 (2,1) / (1,2) が
    現れうる。その点が「確定が推定を吸収したが、反対証拠は消えていない」
    状態、すなわち CLAUDE.md §4 の言う「緊張」である。
    """

    told_true: int
    told_false: int

    def __post_init__(self) -> None:
        for name in ("told_true", "told_false"):
            level = getattr(self, name)
            if level not in (NO_CLAIM, PRESUMED_LEVEL, DEFINITE_LEVEL):
                raise ValueError(f"座標は 0/1/2 のいずれか: {name}={level!r}")

    @classmethod
    def of(cls, value: TruthValue) -> "Evidence":
        return _TO_EVIDENCE[value]

    def collapse(self) -> TruthValue:
        """7値へ畳む。格子外の点は優勢な側の極性・強度で決まる。

        (2,1) → 真、(1,2) → 偽。確定が推定を吸収する併合表の行に一致する。
        """
        t, f = self.told_true, self.told_false
        if t > f:
            return TruthValue.TRUE if t == DEFINITE_LEVEL else TruthValue.PRESUMED_TRUE
        if f > t:
            return TruthValue.FALSE if f == DEFINITE_LEVEL else TruthValue.PRESUMED_FALSE
        if t == NO_CLAIM:
            return TruthValue.UNKNOWN
        if t == PRESUMED_LEVEL:
            return TruthValue.SUSPENDED
        return TruthValue.CONTRADICTION

    def negate(self) -> "Evidence":
        """否定 = 座標交換。「不明の否定は不明」は (0,0) の対称性から従う。"""
        return Evidence(self.told_false, self.told_true)

    def merge(self, other: "Evidence") -> "Evidence":
        """併合 = 座標ごとの max（情報順序の join）。可換・結合的・冪等。"""
        return Evidence(
            max(self.told_true, other.told_true),
            max(self.told_false, other.told_false),
        )

    def weaken(self) -> "Evidence":
        """確定を推定へ落とす。座標を 1 で頭打ちにする。

        矛盾 (2,2) は例外的に不動点とする（従来の weaken と同一。
        「推定条件から導かれた矛盾は保留ではないか」は意味論上の論点だが、
        G0 は表現の変更のみで結論を変えないため、現行の挙動を保つ）。
        """
        if self.told_true == DEFINITE_LEVEL and self.told_false == DEFINITE_LEVEL:
            return self
        return Evidence(
            min(self.told_true, PRESUMED_LEVEL),
            min(self.told_false, PRESUMED_LEVEL),
        )

    @property
    def strength(self) -> int:
        """知識の確定度 = 極性の大きさ |真座標 - 偽座標|。

        確定=2 > 推定=1 > 不明・保留・矛盾=0。従来の strength() と一致する。
        """
        return abs(self.told_true - self.told_false)

    @property
    def tension(self) -> int:
        """反対方向の証拠の量 = min(真座標, 偽座標)。"""
        return min(self.told_true, self.told_false)

    @property
    def hidden_tension(self) -> int:
        """畳んだ7値が表示しない緊張の量。

        (2,1)=真⊕推定偽 と (1,2)=偽⊕推定真 でのみ正になる。
        矛盾・保留は緊張が7値の側に現れているので 0 を返す。
        """
        if self.told_true == self.told_false:
            return 0
        return self.tension

    def __str__(self) -> str:
        note = f"[緊張 {self.hidden_tension}]" if self.hidden_tension else ""
        return f"{self.collapse()}{note}"


_TO_EVIDENCE: dict[TruthValue, Evidence] = {
    TruthValue.TRUE: Evidence(DEFINITE_LEVEL, NO_CLAIM),
    TruthValue.FALSE: Evidence(NO_CLAIM, DEFINITE_LEVEL),
    TruthValue.PRESUMED_TRUE: Evidence(PRESUMED_LEVEL, NO_CLAIM),
    TruthValue.PRESUMED_FALSE: Evidence(NO_CLAIM, PRESUMED_LEVEL),
    TruthValue.UNKNOWN: Evidence(NO_CLAIM, NO_CLAIM),
    TruthValue.SUSPENDED: Evidence(PRESUMED_LEVEL, PRESUMED_LEVEL),
    TruthValue.CONTRADICTION: Evidence(DEFINITE_LEVEL, DEFINITE_LEVEL),
}


def negate(v: TruthValue) -> TruthValue:
    """否定表（CLAUDE.md §4）。「不明の否定は不明」が要。"""
    return Evidence.of(v).negate().collapse()


def strength(v: TruthValue) -> int:
    """知識の確定度。不明・保留・矛盾=0 < 推定=1 < 確定=2。"""
    return Evidence.of(v).strength


def weaken(v: TruthValue) -> TruthValue:
    """確定値を推定値へ弱める。推定条件から発火した規則の結論に適用する。"""
    return Evidence.of(v).weaken().collapse()


def merge(a: TruthValue, b: TruthValue) -> TruthValue:
    """併合表（CLAUDE.md §4）。優先度で解決できなかった複数主張にのみ適用する。可換。

    確定同士の衝突は 矛盾、推定同士の衝突は 保留。
    弱い証拠の衝突を矛盾に格上げしないことが日本語の様相を保つ要点。

    緊張（確定が推定を吸収した際の反対証拠）も要る場合は
    `merge_evidence()` を使い、`Evidence.hidden_tension` を読むこと。
    """
    return merge_evidence(a, b).collapse()


def merge_evidence(a: TruthValue, b: TruthValue) -> Evidence:
    """`merge` の bilattice 版。畳む前の点を返すので緊張が読める。"""
    return Evidence.of(a).merge(Evidence.of(b))


def fold_evidence(values: Iterable[TruthValue]) -> Evidence:
    """真理値列を併合して bilattice の一点にする。不明 (0,0) が単位元。"""
    acc = Evidence.of(TruthValue.UNKNOWN)
    for v in values:
        acc = acc.merge(Evidence.of(v))
    return acc
