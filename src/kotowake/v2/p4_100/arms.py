"""方式 A と B を、同じ `CandidateScorer` の背後に置く。

A と B の違いは**トークナイザと符号化器だけ**である。候補集合、
順位づけの手続き、上書きの条件、指標はすべて共有する。
そうしないと、出た差がモデルの差か条件の差か分からない。

## 上書きは規則層が譲ったときだけ

N5 で NN が凍結を悪化させたのは、点数だけで規則層を上書きしたからである
（分類器 −9.0pt、照合器 −4.3pt、直し 3 に対し壊し 14〜42）。

ここでは `ConservativeArm` が包む。規則層の出力が
parse / validate / Trace-grounding をすべて通っているなら、
**点数に関係なくそれを採る。** NN が出番を得るのは規則層が
自分で失敗を認めた場合だけである。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Sequence

import torch

from ..pipeline import run_jir_pipeline
from .scorers import CandidateScorer


class _BiEncoderArm:
    """双エンコーダに候補 JIR を採点させる共通部分。

    JIR 文字列をそのまま符号化する。述語だけが違う候補なので、
    符号化器は「この文に対してこの述語か」を見ることになる。
    """

    def __init__(self, model, encode_query, encode_candidate, name: str, device: str):
        self._model = model
        self._encode_query = encode_query
        self._encode_candidate = encode_candidate
        self.name = name
        self._device = device

    @torch.no_grad()
    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        query_ids, query_mask = self._encode_query([sentence])
        cand_ids, cand_mask = self._encode_candidate(list(candidates))
        query = self._model.encode(query_ids.to(self._device), query_mask.to(self._device))
        pool = self._model.encode(cand_ids.to(self._device), cand_mask.to(self._device))
        return (query @ pool.T).squeeze(0).tolist()


def morphology_arm(model, vocabulary, device: str = "cpu", *, max_len: int = 96):
    """方式 A。UniDic の分割を語彙にした小型符号化器。"""

    def encode(texts: list[str], length: int):
        ids = torch.tensor([vocabulary.encode(t, length) for t in texts])
        return ids, ids != vocabulary.PAD

    return _BiEncoderArm(
        model.eval(),
        lambda texts: encode(texts, max_len),
        lambda texts: encode(texts, max_len),
        name="A:morphology+compact",
        device=device,
    )


def bert_arm(model, tokenizer, device: str = "cpu", *, max_len: int = 96):
    """方式 B。日本語 BERT。A と同じ interface に揃える。"""

    def encode(texts: list[str], length: int):
        batch = tokenizer(
            texts, padding="max_length", truncation=True,
            max_length=length, return_tensors="pt",
        )
        return batch["input_ids"], batch["attention_mask"].bool()

    return _BiEncoderArm(
        model.eval(),
        lambda texts: encode(texts, max_len),
        lambda texts: encode(texts, max_len),
        name="B:bert+constrained-ranker",
        device=device,
    )


def gate_reason(rule_jir: str, sentence: str = "") -> str:
    """規則層が自分で失敗を認めている理由。空文字なら認めていない（ゲートは閉じる）。

    **この一つの関数がゲートの定義である。** 測定側が同じ条件を別に書けば、
    測っているものと出荷しているものが黙って食い違う。

    ## 見ている信号

    ```text
    命題があるか        空の文書は parse も grounding も通るが、成功ではない
    parse / validate    形式として立っているか
    Trace-grounding     レンダラが Trace に忠実か
    入力被覆            入力の内容語を JIR が拾えているか
    ```

    最後の一つが要るのは、**上の三つが正しさと相関しないため**である。
    calibration 1187 件では自己整合性検査が全件で真になり、そのうち 154 件は
    gold と違う。1187 分の 1187 で真になる述語は条件として機能しない。

    ## 入力被覆をここに入れなかった理由

    入力被覆（入力の内容語を JIR が拾えているか）は gold を要らず、
    calibration では誤り 154 件のうち 105 件を捕らえ、正解 1033 件のうち
    33 件しか誤検知しない。**信号としては本物である。**

    それでもゲートに入れていない。**捕まえる誤りと、直せる誤りが重ならない**からである。
    型付き候補が直せるのは役割の付け替えであり、役割を付け替えても入力の語は
    一つも落ちない。実測すると、被覆をゲートに足した場合、dev_v4 では開放が
    10 → 166 件に増えるのに到達可能な純増は 0 のままで、正解 32 件が
    上書きの危険に晒されるだけだった。**利は無く、害だけがある。**

    `uncovered_tokens` は診断として残す。直せる誤りが被覆と重なるようになったら、
    そのとき根拠付きで足せばよい。

    `sentence` は診断のために受け取るが、判定には使わない。
    """
    del sentence  # 判定には使わない。上の理由による。
    if not _has_statements(rule_jir):
        return "規則出力に命題が無い"
    try:
        result = run_jir_pipeline(rule_jir)
    except Exception as exc:
        return f"pipeline が例外を投げた: {type(exc).__name__}"
    if not result.parse_ok:
        return "規則出力が parse できない"
    if not result.valid_ok:
        return "規則出力が validate を通らない"
    if not result.grounded:
        return "規則出力が Trace-grounding を通らない"
    return ""


_CONTENT_TOKEN = re.compile(r"[一-鿿゠-ヿA-Za-z0-9０-９]{2,}")


def uncovered_tokens(sentence: str, jir: str) -> list[str]:
    """入力の内容語のうち、JIR のどこにも現れないもの。

    2 文字以上の漢字・カタカナ・英数の連なりだけを見る。ひらがなの機能語は
    JIR に現れなくて当然であり、数えれば全件が「未被覆」になる。
    """
    text = unicodedata.normalize("NFKC", str(sentence))
    blob = unicodedata.normalize("NFKC", str(jir))
    seen: list[str] = []
    for token in _CONTENT_TOKEN.findall(text):
        if token not in blob and token not in seen:
            seen.append(token)
    return seen


def _has_statements(jir: str) -> bool:
    """命題行が一行でもあるか。警告コメントだけの文書は命題を持たない。"""
    return any(
        line.strip() and not line.lstrip().startswith("#")
        for line in (jir or "").splitlines()
    )


class ConservativeArm:
    """規則層が自分で失敗を認めたときだけ、NN の順位を使う。

    N5 の教訓の実装である。**valid な規則結果を NN スコアだけで
    上書きしない**（指示 §2 の selection 条件）。

    ## ゲートの開閉を数える

    calibration 1187 件では**全件でゲートが閉じ**、NN の採点が一度も
    使われなかった。それに気付かずに「A と B は同等」と報告したのが
    P4-100 の誤りである。正しくは「このゲートでは A/B の能力は未測定」。

    開閉と、閉じた理由を数えて外から見えるようにする。
    数えていなければ、同じ誤りを繰り返す。
    """

    def __init__(self, inner: CandidateScorer) -> None:
        self._inner = inner
        self.name = f"conservative({inner.name})"
        self.gate_open_count = 0
        self.gate_closed_count = 0
        self.close_reasons: Counter[str] = Counter()

    def reset_counts(self) -> None:
        self.gate_open_count = 0
        self.gate_closed_count = 0
        self.close_reasons = Counter()

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        if not candidates:
            return []
        rule_jir = candidates[0]
        reason = gate_reason(rule_jir, sentence)

        if not reason:
            # 規則層が通っている。NN に上書きさせない。
            self.gate_closed_count += 1
            self.close_reasons["規則出力が健全（上書きしない）"] += 1
            return [1.0] + [0.0] * (len(candidates) - 1)

        self.gate_open_count += 1
        return list(self._inner.score(sentence, candidates))
