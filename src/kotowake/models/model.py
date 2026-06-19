"""小型 Transformer モデル（M5: 自然日本語→JIR 翻訳）。

CLAUDE.md §3: 0.1B〜0.3B の小型モデルに限定し、役割を
「自然日本語 ⇄ JIR の翻訳」だけに絞る。

初期モデル開発パス: 50M → 100M → 300M

この実装は T5 型のエンコーダ-デコーダ Transformer で、
config によるサイズ調整が可能。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KotowakeConfig:
    """モデルサイズ設定。"""

    vocab_size: int = 8000
    d_model: int = 256
    d_ff: int = 1024
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    max_seq_len: int = 512
    pad_token_id: int = 2

    @property
    def num_parameters(self) -> int:
        """おおよそのパラメータ数を計算する。"""
        # 埋め込み
        emb = self.vocab_size * self.d_model
        # エンコーダ層あたり: 4 * d_model^2 + 2 * d_model * d_ff
        enc_per_layer = 4 * self.d_model * self.d_model + 2 * self.d_model * self.d_ff
        dec_per_layer = (
            4 * self.d_model * self.d_model
            + 2 * self.d_model * self.d_ff
            + self.d_model * self.d_model  # cross-attention
        )
        total = emb * 2 + enc_per_layer * self.num_encoder_layers + dec_per_layer * self.num_decoder_layers  # noqa: E501
        return int(total)

    @classmethod
    def small(cls, vocab_size: int = 8000) -> "KotowakeConfig":
        """10M パラメータ構成。"""
        return cls(
            vocab_size=vocab_size,
            d_model=256,
            d_ff=1024,
            num_encoder_layers=4,
            num_decoder_layers=4,
            num_heads=4,
        )

    @classmethod
    def medium(cls, vocab_size: int = 12000) -> "KotowakeConfig":
        """30M パラメータ構成。"""
        return cls(
            vocab_size=vocab_size,
            d_model=384,
            d_ff=1536,
            num_encoder_layers=6,
            num_decoder_layers=6,
            num_heads=6,
        )

    @classmethod
    def base(cls, vocab_size: int = 16000) -> "KotowakeConfig":
        """50M パラメータ構成。"""
        return cls(
            vocab_size=vocab_size,
            d_model=512,
            d_ff=2048,
            num_encoder_layers=6,
            num_decoder_layers=6,
            num_heads=8,
        )


class PositionalEncoding(nn.Module):
    """正弦波位置エンコーディング。"""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class KotowakeModel(nn.Module):
    """T5型 エンコーダ-デコーダ Transformer。

    入力: 自然日本語テキスト（トークンID列）
    出力: JIR テキスト（トークンID列）
    """

    def __init__(self, config: KotowakeConfig):
        super().__init__()
        self.config = config

        self.encoder_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.decoder_embed = nn.Embedding(config.vocab_size, config.d_model)

        self.encoder_pos = PositionalEncoding(
            config.d_model, config.max_seq_len, config.dropout
        )
        self.decoder_pos = PositionalEncoding(
            config.d_model, config.max_seq_len, config.dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.num_encoder_layers
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=config.num_decoder_layers
        )

        self.output_proj = nn.Linear(config.d_model, config.vocab_size)

        # 重み初期化
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """順伝播。

        Args:
            src_ids: (B, S) 入力トークンID
            tgt_ids: (B, T) 目標トークンID
            tgt_mask: (T, T) デコーダの因果マスク
            src_key_padding_mask: (B, S) True の位置を attention から除外
            tgt_key_padding_mask: (B, T) True の位置を attention から除外

        Returns:
            (B, T, V) ロジット
        """
        # エンコーダ
        src_emb = self.encoder_embed(src_ids) * math.sqrt(self.config.d_model)
        src_emb = self.encoder_pos(src_emb)
        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        # デコーダ
        tgt_emb = self.decoder_embed(tgt_ids) * math.sqrt(self.config.d_model)
        tgt_emb = self.decoder_pos(tgt_emb)
        output = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
            memory_mask=None,
        )

        return self.output_proj(output)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """エンコーダのみを実行し、メモリを返す。"""
        src_emb = self.encoder_embed(src_ids) * math.sqrt(self.config.d_model)
        src_emb = self.encoder_pos(src_emb)
        return self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

    def decode_step(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """デコーダを1ステップ実行する。"""
        tgt_emb = self.decoder_embed(tgt_ids) * math.sqrt(self.config.d_model)
        tgt_emb = self.decoder_pos(tgt_emb)
        output = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.output_proj(output)


def create_model(config: KotowakeConfig | None = None) -> KotowakeModel:
    """モデルを作成する。"""
    if config is None:
        config = KotowakeConfig.small()
    model = KotowakeModel(config)
    return model


def count_parameters(model: nn.Module) -> int:
    """パラメータ数をカウントする。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
