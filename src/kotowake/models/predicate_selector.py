"""述語選択器 — 規則層が外した述語名を、文脈から選び直す（N3 の一部）。

docs/nn-input-layer-design.md §6 の N3（差分器）のうち、**述語名の差分**
だけを扱う小さなモデルである。役割の差分や省略補完は含まない。

## 何を解くのか

規則層は参加者も構造も当てるが、述語の呼び名を外す。

```text
在庫が尽きたとき   規則層 尽きる   gold 在庫切れ
安全管理表に目を通した 規則層 通す   gold 確認する
```

入力は「自然文 + 規則層が出した述語」、出力は gold の述語。
**全体を生成させない。** 規則層が正しい部分を壊さないためであり、
CLAUDE.md §2.7 段階3「規則パーサの再現から始め、残差で規則を超える」に沿う。

## 事前学習済み埋め込みを使っていない

`cl-tohoku/bert-base-japanese` はキャッシュに重みが無く、取得は
ダウンロードを伴うので保留した（docs/reports/v2-embedding-floor.md）。
そのため文字単位の埋め込みを一から学習する。

日本語の文字は漢字が意味を担うので、文字単位でも
`点検` と `確認` の間にある程度の手掛かりはある。ただし
`チェック` と `確認` のような借用語の同義は文字からは取れない。
そこが事前学習済み埋め込みで伸びるはずの余地である。

## 超えるべき線

最頻ラベルを常に答える基準線が train で 28.8%、dev で 20.5%。
文字の重なりは 19.8% で、最頻基準線に負けている。
**モデルはまず 20.5%（dev）を超えなければ意味がない。**
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


class BertPredicateSelector(nn.Module):
    """事前学習済み BERT を符号化器にした版。

    単語単独の埋め込み類似度は、文字の重なりにすら負けた
    （10.7% 対 15.3%、docs/reports/v2-embedding-floor.md）。
    だが埋め込みは `チェックする -> 確認する` のような文字を共有しない
    同義を当て、文字の重なりは `出す -> 提出する` のような形態的な対を
    当てる。**相補的である。**

    そこで埋め込みを「辞書引き」ではなく「符号化器の初期値」として使う。
    文脈を読ませたうえで述語を選ばせる方が、語を単独で見るより情報が多い。
    """

    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.2) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )

    def _pool(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        expanded = mask.unsqueeze(-1).float()
        return (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1.0)

    def forward(
        self,
        sentence: torch.Tensor,
        sentence_mask: torch.Tensor,
        rule: torch.Tensor,
        rule_mask: torch.Tensor,
    ) -> torch.Tensor:
        pooled = torch.cat(
            [
                self._pool(sentence, sentence_mask.long()),
                self._pool(rule, rule_mask.long()),
            ],
            dim=-1,
        )
        return self.head(self.dropout(pooled))


@dataclass(frozen=True)
class SelectorConfig:
    vocab_size: int
    num_labels: int
    embed_dim: int = 128
    hidden_dim: int = 192
    num_layers: int = 1
    dropout: float = 0.2
    max_len: int = 160


class PredicateSelector(nn.Module):
    """文字列と規則層の述語から、gold の述語を選ぶ分類器。

    構成は素直な双方向 GRU にした。学習データが 3628 件しかないので、
    大きな模型を置いても過学習するだけである。
    """

    def __init__(self, config: SelectorConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, padding_idx=0)
        self.encoder = nn.GRU(
            config.embed_dim,
            config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
        )
        # 規則層の述語は、文とは別の入力として与える。
        # 文だけから決めさせると、規則層が何を出したかを無視してしまう。
        self.rule_encoder = nn.GRU(
            config.embed_dim,
            config.hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_dim * 4, config.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 2, config.num_labels),
        )

    @staticmethod
    def _pool(output: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """padding を除いた平均プーリング。"""
        expanded = mask.unsqueeze(-1).float()
        summed = (output * expanded).sum(dim=1)
        return summed / expanded.sum(dim=1).clamp(min=1.0)

    def _encode(
        self, rnn: nn.GRU, ids: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """padding を RNN に通さずに符号化する。

        プーリングで mask するだけでは足りない。GRU は padding も
        逐次処理してしまい、双方向の逆側は padding から始まる。
        長さが変わると答えが動く模型になるので、pack して渡す。
        """
        embedded = self.dropout(self.embedding(ids))
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        output, _ = rnn(packed)
        restored, _ = nn.utils.rnn.pad_packed_sequence(
            output, batch_first=True, total_length=ids.size(1)
        )
        return restored

    def forward(
        self,
        sentence: torch.Tensor,
        sentence_mask: torch.Tensor,
        rule: torch.Tensor,
        rule_mask: torch.Tensor,
    ) -> torch.Tensor:
        sent_out = self._encode(self.encoder, sentence, sentence_mask)
        rule_out = self._encode(self.rule_encoder, rule, rule_mask)
        pooled = torch.cat(
            [self._pool(sent_out, sentence_mask), self._pool(rule_out, rule_mask)],
            dim=-1,
        )
        return self.head(pooled)
