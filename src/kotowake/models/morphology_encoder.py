"""方式 A — 形態素優先トークナイザ + 小型 encoder（比較用 baseline）。

AGENTS.md §19.6 の A 側:

```text
A. morphology-first tokenizer + compact encoder / AST-slot heads
```

## 形態素を先に置く理由

CLAUDE.md §2.7 は「助詞・文末形態素が必ず単独トークンになること」を
最優先と書き、助詞が分断されるトークナイザを欠陥と定めている。
日本語の論理標識は助詞と文末に載るので、そこを割られると
標識そのものが消える。

したがって A は UniDic の分割を語彙の単位にする。BERT の
サブワードと違い、「が」「を」「ば」「ない」が必ず一語で立つ。

## 小型である理由

比較の基準線だからである。B（110M の BERT）に対して、
**同じ候補・同じ手続きで小型がどこまで届くか**を測る。
A が B に近ければ、規模ではなく形態素情報が効いていることになる。

## 何を出力するか

候補の JIR に点を付けるだけである。JIR を書かない。
否定・条件・真理値は決めない（それは validator と論理層の仕事）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MorphologyEncoderConfig:
    vocab_size: int
    embed_dim: int = 128
    hidden_dim: int = 192
    projection_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.2


class MorphologyEncoder(nn.Module):
    """形態素列を読む双方向 GRU。文と候補を同じ空間へ写す。

    B（`PredicateMatcher`）と同じ双エンコーダの形にしてある。
    出力層に語彙を持たないので、候補集合を実行時に差し替えられる。
    **A と B の違いをトークナイザと符号化器だけに閉じ込める**ため、
    上の層の形は揃える。
    """

    def __init__(self, config: MorphologyEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size, config.embed_dim, padding_idx=0
        )
        self.rnn = nn.GRU(
            config.embed_dim,
            config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.project = nn.Linear(config.hidden_dim * 2, config.projection_dim)
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def encode(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """padding を RNN に通さない。

        通すと長さで答えが動く。双方向の逆側は padding から始まってしまう。
        """
        embedded = self.dropout(self.embedding(ids))
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        output, _ = self.rnn(packed)
        restored, _ = nn.utils.rnn.pad_packed_sequence(
            output, batch_first=True, total_length=ids.size(1)
        )
        expanded = mask.unsqueeze(-1).float()
        pooled = (restored * expanded).sum(1) / expanded.sum(1).clamp(min=1.0)
        return F.normalize(self.project(pooled), dim=-1)

    def score(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        query = self.encode(query_ids, query_mask)
        candidate = self.encode(candidate_ids, candidate_mask)
        return (query @ candidate.T) * self.log_temperature.exp()

    def forward(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        """バッチ内の他の正解を負例にした対照損失（B と同じ）。"""
        logits = self.score(query_ids, query_mask, candidate_ids, candidate_mask)
        target = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (
            F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
        )


class MorphologyVocabulary:
    """UniDic の分割をそのまま語彙にする。

    表層ではなく `surface` を単位にする。助詞は表層のまま一語で立つので、
    「が」と「を」が別トークンであることが保証される。
    """

    PAD, UNK = 0, 1

    def __init__(self, tokens: list[str]) -> None:
        self._index = {token: i + 2 for i, token in enumerate(tokens)}

    @classmethod
    def build(cls, texts: list[str], min_count: int = 1) -> "MorphologyVocabulary":
        from collections import Counter

        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(cls.tokenize(text))
        tokens = sorted(t for t, n in counts.items() if n >= min_count)
        return cls(tokens)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        from ..nlp.tokenizer import tokenize

        try:
            return [t.surface for t in tokenize(text)]
        except Exception:
            return list(text)

    def __len__(self) -> int:
        return len(self._index) + 2

    def encode(self, text: str, length: int) -> list[int]:
        ids = [self._index.get(t, self.UNK) for t in self.tokenize(text)[:length]]
        return ids + [self.PAD] * (length - len(ids))
