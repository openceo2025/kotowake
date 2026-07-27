"""返答ターンの解析 — 問いに対する短い省略文を読む。

CLAUDE.md §6.1 が独立タスクカテゴリとして挙げているもの:

> 人間の返答は「支払いはもう済んでるよ」のような短い省略文になる。
> 質問文脈があるため述語・役割はほぼ確定しており、平叙文のフル変換より易しい。

したがってこの層は**述語も役割も推定しない**。システムが直前に発した問いの
アトムをそのまま使い、返答から取り出すのは**真理値だけ**である。

```text
問い     : 在庫あり(対象=品) は成り立つか？
返答     : 「あるよ」
読み取り : 在庫あり(対象=品) = 真     ← アトムは問いから継承、真理値だけ返答から
```

## 最重要の制約

「分からない」を偽に潰してはならない。「とは限らない」を否定に潰しても
ならない（CLAUDE.md §4 で最重度のバグと定義されている）。
読み取れない返答は `None` を返し、事実を足さない（fail closed）。

曖昧な返答（「確認していない」など、¬X の主張とも認識状態の報告とも取れるもの）は
**不明側に倒す**。不明なら事実を足さずに問い直すだけで済むが、誤って偽を足すと
知識ベースに嘘が入り、以後の推論すべてが汚染されるためである。

## 既知の限界（G4 の最小版であることの帰結）

読み取るのは極性だけなので、**話題がずれた返答も直前の問いに結び付く**。
「動作確認済か？」に対して「取得済です」と答えれば、動作確認済=真 と解釈される。
話題の一致を検査するには内容照合が要り、それは G4 の本実装（専用 dev プールと
評価指標を伴う）で扱う。現状はこの性質を把握した上で使うこと。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..logic.truth_values import TruthValue

# 判定は「弱い表現を先に見る」順序で行う。
# 「とは限らない」「かもしれない」は「ない」を含むため、
# 素朴な否定判定より必ず先に照合しなければならない。
_PATTERNS: tuple[tuple[str, TruthValue, str], ...] = (
    # --- 不明を主張する表現（否定ではない） ---
    ("とは限らない", TruthValue.UNKNOWN, "不確実（とは限らない）"),
    ("とはかぎらない", TruthValue.UNKNOWN, "不確実（とは限らない）"),
    ("とは言えない", TruthValue.UNKNOWN, "不確実（とは言えない）"),
    ("とはいえない", TruthValue.UNKNOWN, "不確実（とは言えない）"),
    ("断言できない", TruthValue.UNKNOWN, "不確実（断言できない）"),
    ("どちらとも言えない", TruthValue.UNKNOWN, "判断保留"),
    ("どちらともいえない", TruthValue.UNKNOWN, "判断保留"),
    ("わからない", TruthValue.UNKNOWN, "不明（わからない）"),
    ("分からない", TruthValue.UNKNOWN, "不明（わからない）"),
    ("分からん", TruthValue.UNKNOWN, "不明（わからない）"),
    ("不明", TruthValue.UNKNOWN, "不明"),
    ("未確認", TruthValue.UNKNOWN, "不明（未確認）"),
    ("確認していない", TruthValue.UNKNOWN, "不明（未確認）"),
    ("まだ確認していない", TruthValue.UNKNOWN, "不明（未確認）"),
    # --- 推定（弱化された肯定・否定） ---
    # 様相標識は素朴な相槌（そう/ある）より必ず先に見る。
    # 「そう思います」を「そう」で肯定に潰さないため。
    # 「未〜」は否定側。肯定の「〜済」より先に見なければ「未取得」が
    # 「取得」に引っぱられる。
    ("未取得", TruthValue.FALSE, "否定（未取得）"),
    ("未済", TruthValue.FALSE, "否定（未済）"),
    ("未対応", TruthValue.FALSE, "否定（未対応）"),
    ("未実施", TruthValue.FALSE, "否定（未実施）"),
    ("ないかもしれない", TruthValue.PRESUMED_FALSE, "推定偽（ないかもしれない）"),
    ("ないと思う", TruthValue.PRESUMED_FALSE, "推定偽（ないと思う）"),
    ("思わない", TruthValue.PRESUMED_FALSE, "推定偽（思わない）"),
    ("思いません", TruthValue.PRESUMED_FALSE, "推定偽（思いません）"),
    ("ないはず", TruthValue.PRESUMED_FALSE, "推定偽（ないはず）"),
    ("ないだろう", TruthValue.PRESUMED_FALSE, "推定偽（ないだろう）"),
    ("ないでしょう", TruthValue.PRESUMED_FALSE, "推定偽（ないでしょう）"),
    ("かもしれない", TruthValue.PRESUMED_TRUE, "推定真（かもしれない）"),
    ("かもしれません", TruthValue.PRESUMED_TRUE, "推定真（かもしれない）"),
    ("に違いない", TruthValue.PRESUMED_TRUE, "推定真（に違いない）"),
    ("はずです", TruthValue.PRESUMED_TRUE, "推定真（はず）"),
    ("はずだ", TruthValue.PRESUMED_TRUE, "推定真（はず）"),
    ("思います", TruthValue.PRESUMED_TRUE, "推定真（と思う）"),
    ("思う", TruthValue.PRESUMED_TRUE, "推定真（と思う）"),
    ("だろう", TruthValue.PRESUMED_TRUE, "推定真（だろう）"),
    ("でしょう", TruthValue.PRESUMED_TRUE, "推定真（でしょう）"),
    ("たぶん", TruthValue.PRESUMED_TRUE, "推定真（たぶん）"),
    ("おそらく", TruthValue.PRESUMED_TRUE, "推定真（おそらく）"),
    # --- 確定した否定 ---
    ("いいえ", TruthValue.FALSE, "否定（いいえ）"),
    ("いえ", TruthValue.FALSE, "否定（いえ）"),
    ("いや", TruthValue.FALSE, "否定（いや）"),
    ("ううん", TruthValue.FALSE, "否定（ううん）"),
    ("違います", TruthValue.FALSE, "否定（違う）"),
    ("違う", TruthValue.FALSE, "否定（違う）"),
    ("ちがう", TruthValue.FALSE, "否定（違う）"),
    ("していない", TruthValue.FALSE, "否定（していない）"),
    ("してない", TruthValue.FALSE, "否定（してない）"),
    ("済んでいない", TruthValue.FALSE, "否定（済んでいない）"),
    ("済んでない", TruthValue.FALSE, "否定（済んでない）"),
    ("まだです", TruthValue.FALSE, "否定（まだ）"),
    ("まだ", TruthValue.FALSE, "否定（まだ）"),
    ("ありません", TruthValue.FALSE, "否定（ありません）"),
    ("ございません", TruthValue.FALSE, "否定（ございません）"),
    ("ない", TruthValue.FALSE, "否定（ない）"),
    ("なかった", TruthValue.FALSE, "否定（なかった）"),
    ("ません", TruthValue.FALSE, "否定（ません）"),
    # --- 確定した肯定 ---
    ("はい", TruthValue.TRUE, "肯定（はい）"),
    ("ええ", TruthValue.TRUE, "肯定（ええ）"),
    ("うん", TruthValue.TRUE, "肯定（うん）"),
    ("そうです", TruthValue.TRUE, "肯定（そうです）"),
    ("その通り", TruthValue.TRUE, "肯定（その通り）"),
    ("そのとおり", TruthValue.TRUE, "肯定（その通り）"),
    ("もちろん", TruthValue.TRUE, "肯定（もちろん）"),
    ("済んでいます", TruthValue.TRUE, "肯定（済んでいます）"),
    ("済んでます", TruthValue.TRUE, "肯定（済んでます）"),
    ("済んでいる", TruthValue.TRUE, "肯定（済んでいる）"),
    ("済んでる", TruthValue.TRUE, "肯定（済んでる）"),
    ("済んだ", TruthValue.TRUE, "肯定（済んだ）"),
    ("終わってます", TruthValue.TRUE, "肯定（終わってます）"),
    ("終わった", TruthValue.TRUE, "肯定（終わった）"),
    # ビジネス文書で頻出する「〜済」。「未取得」等は上で先に否定側へ振ってある。
    ("済みです", TruthValue.TRUE, "肯定（済み）"),
    ("済です", TruthValue.TRUE, "肯定（済）"),
    ("済み", TruthValue.TRUE, "肯定（済み）"),
    ("取得済", TruthValue.TRUE, "肯定（取得済）"),
    ("確認済", TruthValue.TRUE, "肯定（確認済）"),
    ("承認済", TruthValue.TRUE, "肯定（承認済）"),
    ("対応済", TruthValue.TRUE, "肯定（対応済）"),
    ("完了", TruthValue.TRUE, "肯定（完了）"),
    ("あります", TruthValue.TRUE, "肯定（あります）"),
    ("あるよ", TruthValue.TRUE, "肯定（ある）"),
    ("ある", TruthValue.TRUE, "肯定（ある）"),
    ("した", TruthValue.TRUE, "肯定（した）"),
    ("しました", TruthValue.TRUE, "肯定（しました）"),
    ("そう", TruthValue.TRUE, "肯定（そう）"),
)

# 文末の飾りだけを落とす。意味を持つ形態素は削らない。
_TRAILING = re.compile(r"[。．\.！!？\?、,\s]+$")


@dataclass(frozen=True)
class ResponseReading:
    """返答から読み取れた真理値と、その根拠。"""

    value: TruthValue
    matched: str
    reason: str

    @property
    def assertable(self) -> bool:
        """事実として状態に足してよいか。

        不明は「答えが得られなかった」であって事実ではない。
        足してしまうと「分からない」が知識になってしまう。
        """
        return self.value is not TruthValue.UNKNOWN

    def describe(self) -> str:
        return f"{self.reason} → {self.value}"


def normalize(text: str) -> str:
    """比較用の正規化。全角/半角と空白の揺れだけを吸収する。"""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(normalized.split())
    return _TRAILING.sub("", normalized)


def parse_response(text: str) -> ResponseReading | None:
    """短い返答から真理値だけを読み取る。

    述語も役割も推定しない（問いから継承する前提）。
    読み取れなければ None を返す。呼び出し側は事実を足してはならない。
    """
    normalized = normalize(text)
    if not normalized:
        return None

    for pattern, value, reason in _PATTERNS:
        if pattern in normalized:
            return ResponseReading(value=value, matched=pattern, reason=reason)
    return None
