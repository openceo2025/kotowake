"""候補に点を付ける側の共通 interface。

A（形態素 + 小型 encoder）と B（日本語 BERT）は、この一つの型を
満たすことで同じ土俵に乗る。**候補の生成には関与しない。**

## 上書きは規則層が譲ったときだけ

`override_allowed` が偽なら、点数に関係なく規則層の出力を採る。
N5 の失敗はここを緩めたことで起きた（分類器 −9.0pt、照合器 −4.3pt）。
規則出力が invalid / unknown / 明示的 low-confidence のときだけ
NN 候補に道を譲る。
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class CandidateScorer(Protocol):
    """候補列に実数のスコアを返すもの。

    返す長さは候補数と一致しなければならない。
    高いほど良いとする。
    """

    name: str

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        ...


class RuleOnlyScorer:
    """規則層の出力（＝先頭の候補）だけを選ぶ基準線。

    A/B のどちらでもない。**両者が超えるべき線**である。
    N5 の時点で凍結 26.8% を出しているのはこの構成であり、
    これを下回る方式は採用しない。
    """

    name = "rule-only"

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        return [1.0] + [0.0] * (len(candidates) - 1)


class OracleScorer:
    """gold を知っている架空の採点者。上限の測定にだけ使う。

    **これは評価ではない。** 候補生成が gold に届いているかを見るための
    道具であり、モデルの比較に混ぜてはならない。
    `harness` の oracle@k はこれを使わず、候補列を直接調べる。
    """

    name = "oracle"

    def __init__(self, gold_jir: str) -> None:
        self._gold = gold_jir

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        from ...evaluation.v2 import evaluate_jir_prediction

        out = []
        for candidate in candidates:
            try:
                out.append(
                    1.0
                    if evaluate_jir_prediction(self._gold, candidate).content_match
                    else 0.0
                )
            except Exception:
                out.append(0.0)
        return out
