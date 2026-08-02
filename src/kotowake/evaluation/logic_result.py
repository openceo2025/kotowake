"""論理実行結果を**意味で**比較する。

## なぜ必要か

以前は `LogicResultRecord.to_jsonable()` 同士を等値比較していた。
そこには `query_id` が入っている。

```text
gold: {"query_id": "Q1", "atom": "点検する(主体=A, 対象=B)", "value": "真"}
rule: {"query_id": "Q2", "atom": "点検する(主体=A, 対象=B)", "value": "真"}
                ↑ ここだけ違う
```

同じ結論なのに不一致と数えていた。**採番は論理の内容ではない。**
質問が何番目に書かれたかで正しさが変わってはいけない。

calibration ではこの偽陰性のせいで 33.7% と出ていた。その 33.7% は
**質問を持たない 400 件の空結果同士が一致した数**であり、
論理性能ではなかった。意味で比べると 633/787 = 80.4% である。

## 何を無視し、何を見るか

```text
無視する : query_id / statement ID / 出現順
見る     : (atom, value) の multiset
```

multiset にするのは、同じ結論が二度出ることに意味があるからである。
集合にすると重複数の差が消える。

## 分母

質問を持たない例は論理結果を持ちようがない。**分母から外す。**
外した数を `applicable_count` として必ず出す。出さなければ、
質問なしの例が「一致」として混ざり、指標が水増しされる。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

_SPACES = re.compile(r"\s+")


_ATOM = re.compile(r"^(?P<pred>[^(]+)\((?P<args>.*)\)$")


def normalize_atom(atom: str) -> str:
    """アトムを、役割の順序に依らない正準形にする。

    NFKC で全角と半角を揃え、空白を落とし、**役割を並べ替える。**

    以前は空白除去だけだった。「パーサが同じ順で出すから並べ替え不要」と
    書いていたが、それはパーサの実装に寄りかかった仮定である。
    `確認する(主体=A, 対象=B)` と `確認する(対象=B, 主体=A)` は同じアトムで
    あり、比較器がそれを知っているべきである。
    """
    folded = _SPACES.sub("", unicodedata.normalize("NFKC", atom))
    matched = _ATOM.match(folded)
    if not matched:
        return folded
    args = [chunk for chunk in matched.group("args").split(",") if chunk]
    return f"{matched.group('pred')}({','.join(sorted(args))})"


def query_multiset(result: Any) -> Counter[tuple[str, str]]:
    """論理結果から (atom, value) の multiset を作る。

    `query_id` は読まない。順序も保たない。
    """
    if result is None:
        return Counter()
    if hasattr(result, "to_jsonable"):
        result = result.to_jsonable()
    queries: Iterable[Mapping[str, Any]] = (result or {}).get("queries", ()) or ()
    return Counter(
        (normalize_atom(str(q.get("atom", ""))), str(q.get("value", "")).strip())
        for q in queries
    )


@dataclass(frozen=True)
class LogicResultComparison:
    """一件分の比較結果。"""

    applicable: bool
    match: bool
    missing: tuple[tuple[str, str], ...] = ()
    spurious: tuple[tuple[str, str], ...] = ()
    value_differs: tuple[str, ...] = ()

    @property
    def reason(self) -> str:
        if not self.applicable:
            return "質問なし（分母から外す）"
        if self.match:
            return "一致"
        if self.value_differs:
            return "真理値が違う"
        if self.missing and self.spurious:
            return "アトムが違う"
        if self.missing:
            return "質問の結論が欠けている"
        return "余分な結論がある"


def compare_logic_results(gold: Any, predicted: Any) -> LogicResultComparison:
    """意味で比較する。採番・順序は見ない。

    gold に質問が無ければ `applicable=False` を返す。
    その場合 `match` は真にしない（分母から外すのであって、
    一致として数えるのではない）。
    """
    want = query_multiset(gold)
    got = query_multiset(predicted)

    if not want:
        return LogicResultComparison(applicable=False, match=False)

    if want == got:
        return LogicResultComparison(applicable=True, match=True)

    missing = want - got
    spurious = got - want

    # アトムは合っているが真理値が違うものを分ける
    want_atoms = {atom for atom, _v in missing}
    got_atoms = {atom for atom, _v in spurious}
    shared = want_atoms & got_atoms

    return LogicResultComparison(
        applicable=True,
        match=False,
        missing=tuple(sorted(missing.elements())),
        spurious=tuple(sorted(spurious.elements())),
        value_differs=tuple(sorted(shared)),
    )


@dataclass(frozen=True)
class LogicResultSummary:
    """集計。`applicable_count` を必ず持つ。"""

    matched: int
    applicable_count: int
    total: int
    reasons: Mapping[str, int]

    @property
    def rate(self) -> float:
        return self.matched / self.applicable_count if self.applicable_count else 0.0

    def render(self) -> str:
        lines = [
            f"logic_result_match : {self.matched}/{self.applicable_count}"
            f" = {self.rate:.1%}",
            f"  applicable_count : {self.applicable_count}"
            f"（全 {self.total} 件中。質問なしの "
            f"{self.total - self.applicable_count} 件は分母から外した）",
        ]
        for reason, n in sorted(self.reasons.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {n:>5}  {reason}")
        return "\n".join(lines)


def summarize_logic_results(
    pairs: Iterable[tuple[Any, Any]]
) -> LogicResultSummary:
    matched = applicable = total = 0
    reasons: Counter[str] = Counter()
    for gold, predicted in pairs:
        total += 1
        comparison = compare_logic_results(gold, predicted)
        if not comparison.applicable:
            continue
        applicable += 1
        matched += comparison.match
        if not comparison.match:
            reasons[comparison.reason] += 1
    return LogicResultSummary(matched, applicable, total, dict(reasons))
