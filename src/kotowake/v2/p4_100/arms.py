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


class ConservativeArm:
    """規則層が自分で失敗を認めたときだけ、NN の順位を使う。

    N5 の教訓の実装である。**valid な規則結果を NN スコアだけで
    上書きしない**（指示 §2 の selection 条件）。
    """

    def __init__(self, inner: CandidateScorer) -> None:
        self._inner = inner
        self.name = f"conservative({inner.name})"

    def score(self, sentence: str, candidates: Sequence[str]) -> Sequence[float]:
        if not candidates:
            return []
        rule_jir = candidates[0]
        try:
            result = run_jir_pipeline(rule_jir)
            rule_is_sound = result.parse_ok and result.valid_ok and result.grounded
        except Exception:
            rule_is_sound = False

        if rule_is_sound:
            # 規則層が通っている。NN に上書きさせない。
            return [1.0] + [0.0] * (len(candidates) - 1)
        return list(self._inner.score(sentence, candidates))
