"""不足前提の順序づけ — 「どの問いを先に聞くか」（roadmap-v3 G5）。

エンジンは不足前提の**集合**を漏れなく求める（`_missing_premises`）。
しかしそれは発見順に並んでいるだけで、優先順位を持たない。
本モジュールは、その集合の**順序**だけを決める。

## 未知次元という見方

答えが定まらないとき、未知の前提が張る空間の次元は不足前提の個数である。

```text
dim(未知) = len(missing)
```

ある前提 m を聞くと、その答えによって次元が落ちる。落ち幅が大きい問いほど
情報利得が高い。「解を確定させるための未知数は何か。それを同定するには
どのような情報が必要か」という問いが、ここで次元の削減量として数になる。

## 利得の測り方（決定的・エンジン接地）

確率モデルは使わない。各不足前提 m に対して、真と偽を**実際に仮定して
推論を回し直し**、結果を観測する。

```text
決定的 (decisive)   : どちらの仮定でも目標が定まる
                      -> 答えが何であれ問いは解決する。最良。
片側決定 (one_sided): 片方の仮定でだけ目標が定まる
削減量 (reduction)  : 他の不足前提が平均何件消えるか（次元の落ち幅）
被覆 (coverage)     : この前提を条件に持つ規則の数
```

## 譲らない境界

```text
集合の完全性 : 記号エンジンが担保する。本モジュールは集合を増減させない。
順序         : 本モジュールが決める。
真理の権威   : 一切持たない。結論・真理値・矛盾解決を変更しない。
```

`affinity` は同点時の最終タイブレークにのみ効く任意の補助である
（ベクトル層を注入する口。logic/ は標準ライブラリのみを保つため、
インポートせず呼び出し可能オブジェクトとして受け取る）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from typing import TYPE_CHECKING

from .atoms import Atom
from .engine import Fact, MissingPremise, Rule, infer
from .truth_values import TruthValue

if TYPE_CHECKING:  # pragma: no cover - 型のためだけの参照
    from .trace import InquiryOrdering

# 仮定して試す値。確定値のみ（推定を仮定しても情報にならない）。
DEFAULT_HYPOTHESES: tuple[TruthValue, ...] = (TruthValue.TRUE, TruthValue.FALSE)

# 目標との構造的近さを返す任意の関数。既定では使わない。
AffinityFn = Callable[[Atom, Atom], float]


@dataclass(frozen=True)
class Hypothesis:
    """ある前提に値を仮定したときの観測結果。"""

    assumed: TruthValue
    goal_value: TruthValue
    remaining: int  # 仮定後に残る不足前提の数 = 残る未知次元

    @property
    def determined(self) -> bool:
        return self.goal_value is not TruthValue.UNKNOWN

    def describe(self) -> str:
        if self.determined:
            return f"{self.assumed} と仮定すれば {self.goal_value} に定まる"
        return f"{self.assumed} と仮定しても未確定（残る不足前提 {self.remaining}）"


@dataclass(frozen=True)
class InquiryScore:
    """1つの不足前提に対する情報利得。"""

    premise: MissingPremise
    hypotheses: tuple[Hypothesis, ...]
    coverage: int
    affinity: float = 0.0
    baseline_dimension: int = 0

    @property
    def atom(self) -> Atom:
        return self.premise.atom

    @property
    def determining(self) -> tuple[Hypothesis, ...]:
        return tuple(h for h in self.hypotheses if h.determined)

    @property
    def decisive(self) -> bool:
        """どちらの仮定でも目標が定まる。答えが何であれ問いが解決する。"""
        return bool(self.hypotheses) and all(h.determined for h in self.hypotheses)

    @property
    def one_sided(self) -> bool:
        return 0 < len(self.determining) < len(self.hypotheses)

    @property
    def dimension_drop(self) -> int:
        """未知次元の落ち幅の合計（仮定を跨いだ総和）。

        目標が定まる仮定では、残る不足前提に関わらず問いが終わるので
        基準次元ぶんの削減として数える。
        """
        total = 0
        for h in self.hypotheses:
            if h.determined:
                total += self.baseline_dimension
            else:
                total += max(self.baseline_dimension - h.remaining, 0)
        return total

    @property
    def best_drop(self) -> int:
        """1回の答えで落ちる未知次元の最大値。

        `dimension_drop` は仮定を跨いだ合計（並べ替えの鍵）だが、
        利用者に示すのは「1つ答えたら何件減るか」でなければならない。
        """
        best = 0
        for h in self.hypotheses:
            drop = self.baseline_dimension if h.determined else max(
                self.baseline_dimension - h.remaining, 0
            )
            best = max(best, drop)
        return best

    @property
    def sort_key(self) -> tuple:
        """降順に並べるための鍵。完全に決定的。"""
        return (
            0 if self.decisive else 1,
            -len(self.determining),
            -self.dimension_drop,
            -self.coverage,
            -self.affinity,
            str(self.atom),
        )

    def reason(self) -> str:
        """なぜこの順位なのかを日本語で説明する。"""
        if self.decisive:
            head = "真偽どちらが分かっても結論が定まる"
        elif self.one_sided:
            side = "/".join(str(h.assumed) for h in self.determining)
            head = f"{side} の場合に結論が定まる"
        elif self.best_drop:
            head = f"答えが分かれば未知の前提が {self.best_drop} 件減る"
        else:
            head = "単独では結論を動かさない"
        parts = [head, f"{self.coverage} 個の規則の条件"]
        if self.affinity:
            parts.append(f"目標との構造的近さ {self.affinity:.3f}")
        return "、".join(parts)

    def describe(self) -> str:
        lines = [f"{self.atom}: {self.reason()}"]
        for h in self.hypotheses:
            lines.append(f"    - {h.describe()}")
        return "\n".join(lines)


@dataclass(frozen=True)
class InquiryPlan:
    """不足前提を情報利得順に並べた計画。"""

    goal: Atom
    scores: tuple[InquiryScore, ...]

    @property
    def dimension(self) -> int:
        """現在の未知次元 = 不足前提の個数。"""
        return len(self.scores)

    @property
    def first(self) -> InquiryScore | None:
        return self.scores[0] if self.scores else None

    @property
    def ordered_premises(self) -> tuple[MissingPremise, ...]:
        """情報利得順に並べ替えた不足前提。集合としては入力と同一。"""
        return tuple(score.premise for score in self.scores)

    def describe(self) -> str:
        if not self.scores:
            return ""
        lines = [
            f"未知の前提は {self.dimension} 件。情報利得の高い順に問う。",
            "",
        ]
        for index, score in enumerate(self.scores, start=1):
            lines.append(f"  {index}. {score.atom}")
            lines.append(f"     理由: {score.reason()}")
        return "\n".join(lines)

    def to_trace_step(self) -> "InquiryOrdering":
        """順序づけの根拠を証明列のステップにする。

        「なぜこの問いを先に選んだか」を捨てないための記録である
        （AGENTS.md §15: 証明列を捨てる変更は禁止）。
        """
        from .trace import InquiryOrdering

        return InquiryOrdering(
            self.goal,
            self.dimension,
            tuple((str(s.atom), s.reason()) for s in self.scores),
        )

    def to_jsonable(self) -> dict:
        return {
            "goal": str(self.goal),
            "dimension": self.dimension,
            "ordered": [
                {
                    "atom": str(s.atom),
                    "via_rule": s.premise.via_rule,
                    "decisive": s.decisive,
                    "one_sided": s.one_sided,
                    "dimension_drop": s.dimension_drop,
                    "best_drop": s.best_drop,
                    "coverage": s.coverage,
                    "affinity": s.affinity,
                    "reason": s.reason(),
                    "hypotheses": [
                        {
                            "assumed": str(h.assumed),
                            "goal_value": str(h.goal_value),
                            "remaining": h.remaining,
                        }
                        for h in s.hypotheses
                    ],
                }
                for s in self.scores
            ],
        }


def _coverage(atom: Atom, rules: Sequence[Rule]) -> int:
    """この前提を条件に持つ規則の数。"""
    count = 0
    for rule in rules:
        for condition in rule.conditions:
            if condition.atom.predicate == atom.predicate:
                count += 1
                break
    return count


def plan_inquiry(
    goal: Atom,
    facts: Sequence[Fact],
    rules: Sequence[Rule],
    priorities: Iterable[tuple[str, str]] = (),
    *,
    affinity: AffinityFn | None = None,
    hypotheses: Sequence[TruthValue] = DEFAULT_HYPOTHESES,
) -> InquiryPlan:
    """不足前提を情報利得順に並べる。

    集合そのものはエンジンが決めた通りで、増やしも減らしもしない。
    本関数が決めるのは順序だけである。
    """
    facts = tuple(facts)
    rules = tuple(rules)
    priorities = tuple(priorities)

    result = infer(facts, rules, priorities).query(goal)
    missing = result.missing
    baseline = len(missing)
    if baseline == 0:
        return InquiryPlan(goal, ())

    scores: list[InquiryScore] = []
    for index, premise in enumerate(missing):
        observed: list[Hypothesis] = []
        for assumed in hypotheses:
            # 仮定した事実を足して推論をやり直す。既存の状態は壊さない。
            hypothetical = facts + (
                Fact(f"__仮定{index}", premise.atom, assumed),
            )
            trial = infer(hypothetical, rules, priorities).query(goal)
            observed.append(
                Hypothesis(
                    assumed=assumed,
                    goal_value=trial.value,
                    remaining=len(trial.missing),
                )
            )
        scores.append(
            InquiryScore(
                premise=premise,
                hypotheses=tuple(observed),
                coverage=_coverage(premise.atom, rules),
                affinity=affinity(premise.atom, goal) if affinity else 0.0,
                baseline_dimension=baseline,
            )
        )

    scores.sort(key=lambda s: s.sort_key)
    return InquiryPlan(goal, tuple(scores))
