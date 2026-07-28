"""述語照合器 — 訓練で一度も見ていない述語でも選べるようにする。

## なぜ分類器では駄目なのか

`predicate_selector` は 76 択の分類器である。出力層が訓練時のラベル集合に
固定されているので、**見たことのない述語は原理的に出せない**。
held-out dev のラベル 28 種のうち 11 種が訓練に無く、それだけで上限が
76.9% に落ちていた。

実運用では述語は開いている。新しい業務語彙が来るたびに再訓練するのでは、
「日本語だから小型NNで足りる」（CLAUDE.md §1）という主張が立たない。

## 双エンコーダにする

文の側と候補述語の側を別々に符号化し、類似度で選ぶ。

```text
文 + 規則層の述語  ──encode──>  q
候補述語           ──encode──>  c1, c2, ... cN
                                 ↓
                          score = q · ci
```

出力層に語彙を持たないので、**推論時の候補集合は訓練と無関係に差し替え
られる**。未知の述語も、候補として渡されれば選べる。

これは CLAUDE.md §2.1 の「NN は入出力インターフェースであって推論者では
ない」に沿う。NN は候補に点を付けるだけで、候補集合そのものは規則層と
文書の語彙が決める。

## 訓練

同じバッチ内の他の正解を負例に使う（in-batch negatives）。
候補側の符号化器は文側と重みを共有する。述語は短い文字列なので、
別々の符号化器を持つほど情報が無い。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PredicateMatcher(nn.Module):
    """文と候補述語を同じ空間に置き、内積で照合する。

    温度は学習させる。固定値を選ぶ根拠が無く、データに決めさせた方が
    再現しやすい。
    """

    def __init__(self, model_name: str, projection_dim: int = 256) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.project = nn.Linear(hidden, projection_dim)
        # log 空間で持つ。負にならず、勾配も素直である。
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def encode(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state
        expanded = mask.unsqueeze(-1).float()
        pooled = (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1.0)
        return F.normalize(self.project(pooled), dim=-1)

    def score(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        """(バッチ, 候補数) の類似度行列を返す。"""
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
        """バッチ内の他の正解を負例にした対照損失。

        i 番目の問い合わせの正解は i 番目の候補である、という前提で
        対角線を正解にする。同じバッチに同じ述語が二度入ると、
        正しい候補を負例として押し下げてしまうので、
        呼び出し側でバッチ内の述語が重ならないようにする。
        """
        logits = self.score(query_ids, query_mask, candidate_ids, candidate_mask)
        target = torch.arange(logits.size(0), device=logits.device)
        # 文→述語 と 述語→文 の両方向。片方向だけだと空間が歪む。
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
