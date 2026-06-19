"""訓練スクリプト（M5: 自然日本語→JIR 翻訳モデル）。

CLAUDE.md §2.7 段階3（蒸留と残差学習）より前の、初期訓練。
12タスク（AGENTS.md §12）のうちタスク9（自然文→JIR）をメインターゲットとする。

使い方:
  python -m kotowake.models.train \
    --data_dir ./data \
    --output_dir ./checkpoints \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from ..jir.normalize import canonicalize_statement_ids
from ..jir.parser import parse_document
from .model import KotowakeConfig, KotowakeModel, count_parameters
from .tokenizer import MorphTokenizer, train_tokenizer


@dataclass
class TrainConfig:
    """訓練設定。"""

    # データ
    data_path: str = "train_data.jsonl"
    val_path: str = ""
    # モデル
    model_config: KotowakeConfig = field(default_factory=KotowakeConfig.small)
    # トークナイザ
    vocab_size: int = 8000
    tokenizer_path: str = ""
    # 訓練
    output_dir: str = "./checkpoints"
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    log_every: int = 100
    save_every: int = 5
    decoder_input_dropout: float = 0.0
    # デバイス
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class TranslationDataset(Dataset):
    """自然文→JIR 翻訳データセット。"""

    def __init__(self, pairs: list[tuple[str, str]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.pairs[idx]


def collate_fn(
    batch: list[tuple[str, str]],
    tokenizer: MorphTokenizer,
    max_len: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """バッチをパディングする。"""
    src_texts = [item[0] for item in batch]
    tgt_texts = [item[1] for item in batch]

    src_ids = [
        _add_special_tokens(tokenizer.encode(t), tokenizer.bos_id, tokenizer.eos_id, max_len)
        for t in src_texts
    ]
    tgt_ids = [
        _add_special_tokens(tokenizer.encode(t), tokenizer.bos_id, tokenizer.eos_id, max_len)
        for t in tgt_texts
    ]

    # パディング
    src_max = max(len(ids) for ids in src_ids)
    tgt_max = max(len(ids) for ids in tgt_ids)

    src_padded = torch.full((len(batch), src_max), tokenizer.pad_id, dtype=torch.long)
    tgt_padded = torch.full((len(batch), tgt_max), tokenizer.pad_id, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_ids, tgt_ids)):
        src_padded[i, :len(s)] = torch.tensor(s)
        tgt_padded[i, :len(t)] = torch.tensor(t)

    return src_padded, tgt_padded


def _add_special_tokens(
    ids: list[int],
    bos_id: int,
    eos_id: int,
    max_len: int,
) -> list[int]:
    if max_len < 2:
        return ids[:max_len]
    return [bos_id, *ids[: max_len - 2], eos_id]


def _generate_causal_mask(sz: int, device: torch.device) -> torch.Tensor:
    """因果マスク。True の位置は attention できない。"""
    return torch.triu(torch.ones((sz, sz), dtype=torch.bool, device=device), diagonal=1)


def _apply_decoder_input_dropout(
    tgt_input: torch.Tensor,
    tokenizer: MorphTokenizer,
    dropout: float,
) -> torch.Tensor:
    """Teacher forcing の target-prefix 依存を弱める。

    構文トークンと特殊トークンは保持し、内容トークンだけを確率的に <unk> へ
    置換する。これにより decoder が encoder memory を使う圧を上げる。
    """

    if dropout <= 0:
        return tgt_input

    protected_ids = {
        tokenizer.pad_id,
        tokenizer.bos_id,
        tokenizer.eos_id,
        tokenizer.unk_id,
        tokenizer.piece_to_id("▁"),
        tokenizer.piece_to_id("事実"),
        tokenizer.piece_to_id("規則"),
        tokenizer.piece_to_id("例外"),
        tokenizer.piece_to_id("質問"),
        tokenizer.piece_to_id("もし"),
        tokenizer.piece_to_id("ならば"),
        tokenizer.piece_to_id("かつ"),
        tokenizer.piece_to_id(":"),
        tokenizer.piece_to_id("="),
        tokenizer.piece_to_id("("),
        tokenizer.piece_to_id(")"),
        tokenizer.piece_to_id(","),
        tokenizer.piece_to_id("?"),
    }
    protected_ids.discard(-1)

    out = tgt_input.clone()
    protected = torch.zeros_like(out, dtype=torch.bool)
    for token_id in protected_ids:
        protected |= out == token_id
    drop_mask = torch.rand(out.shape, device=out.device) < min(dropout, 1.0)
    out[drop_mask & ~protected] = tokenizer.unk_id
    return out


def train_epoch(
    model: KotowakeModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    tokenizer: MorphTokenizer,
    config: TrainConfig,
    epoch: int,
) -> float:
    """1エポックの訓練を実行し、平均損失を返す。"""
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for step, (src, tgt) in enumerate(dataloader):
        src = src.to(config.device)
        tgt = tgt.to(config.device)

        # デコーダ入力（右シフト）とターゲット
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        tgt_input = _apply_decoder_input_dropout(
            tgt_input,
            tokenizer,
            config.decoder_input_dropout,
        )

        # マスク
        tgt_mask = _generate_causal_mask(tgt_input.size(1), config.device)
        src_pad_mask = src == tokenizer.pad_id
        tgt_pad_mask = tgt_input == tokenizer.pad_id

        # 順伝播
        logits = model(
            src,
            tgt_input,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_pad_mask,
            tgt_key_padding_mask=tgt_pad_mask,
        )
        # logits: (B, T-1, V), tgt_output: (B, T-1)

        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_output.reshape(-1),
            ignore_index=tokenizer.pad_id,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        if scheduler:
            scheduler.step()

        nonpad_tokens = int((tgt_output != tokenizer.pad_id).sum().item())
        total_loss += loss.item() * nonpad_tokens
        total_tokens += nonpad_tokens

        if config.log_every > 0 and step % config.log_every == 0:
            print(f"  Epoch {epoch} step {step}: loss = {loss.item():.4f}")

    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def validate(
    model: KotowakeModel,
    dataloader: DataLoader,
    tokenizer: MorphTokenizer,
    config: TrainConfig,
) -> float:
    """検証損失を計算する。"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for src, tgt in dataloader:
        src = src.to(config.device)
        tgt = tgt.to(config.device)

        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        tgt_mask = _generate_causal_mask(tgt_input.size(1), config.device)
        src_pad_mask = src == tokenizer.pad_id
        tgt_pad_mask = tgt_input == tokenizer.pad_id

        logits = model(
            src,
            tgt_input,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_pad_mask,
            tgt_key_padding_mask=tgt_pad_mask,
        )
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_output.reshape(-1),
            ignore_index=tokenizer.pad_id,
        )

        nonpad_tokens = int((tgt_output != tokenizer.pad_id).sum().item())
        total_loss += loss.item() * nonpad_tokens
        total_tokens += nonpad_tokens

    return total_loss / max(total_tokens, 1)


def load_pairs(data_path: str) -> list[tuple[str, str]]:
    """JSONLからペアを読み込む。"""
    pairs = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            try:
                jir = canonicalize_statement_ids(parse_document(obj["jir"])).render()
            except Exception as e:
                raise ValueError(
                    f"{data_path}:{line_no}: JIRを正規化できません: {e}"
                ) from e
            pairs.append((obj["natural"], jir))
    return pairs


def train(config: TrainConfig) -> KotowakeModel:
    """訓練を実行する。"""
    os.makedirs(config.output_dir, exist_ok=True)

    # データ読み込み
    print(f"Loading data from {config.data_path}")
    train_pairs = load_pairs(config.data_path)
    print(f"  {len(train_pairs)} training pairs")

    val_pairs = []
    if config.val_path and os.path.exists(config.val_path):
        val_pairs = load_pairs(config.val_path)
        print(f"  {len(val_pairs)} validation pairs")

    # トークナイザ
    tokenizer_path = config.tokenizer_path
    if not tokenizer_path:
        # 出力ディレクトリに既存のトークナイザがあれば使う
        default_tok_path = os.path.join(config.output_dir, "kotowake_tokenizer.model")
        if os.path.exists(default_tok_path):
            tokenizer_path = default_tok_path

    if tokenizer_path and os.path.exists(tokenizer_path):
        print(f"Loading tokenizer from {tokenizer_path}")
        from .tokenizer import load_tokenizer
        tokenizer = load_tokenizer(tokenizer_path)
    else:
        print("Training tokenizer...")
        all_texts = [p[0] for p in train_pairs]
        all_jir = [p[1] for p in train_pairs]
        tokenizer = train_tokenizer(
            all_texts,
            vocab_size=config.vocab_size,
            output_dir=config.output_dir,
            jir_texts=all_jir,
        )
        print(f"  vocab_size={tokenizer.vocab_size}")

    # モデル
    config.model_config.vocab_size = tokenizer.vocab_size
    config.model_config.pad_token_id = tokenizer.pad_id
    model = KotowakeModel(config.model_config).to(config.device)
    print(f"Model: {count_parameters(model):,} parameters")

    # データセット
    train_dataset = TranslationDataset(train_pairs)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer, config.model_config.max_seq_len),
    )

    val_loader = None
    if val_pairs:
        val_dataset = TranslationDataset(val_pairs)
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, tokenizer, config.model_config.max_seq_len),
        )

    # 最適化
    optimizer = AdamW(model.parameters(), lr=config.lr)
    total_steps = config.epochs * len(train_loader)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    # 訓練ループ
    best_val_loss = float("inf")
    for epoch in range(1, config.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, tokenizer, config, epoch
        )
        elapsed = time.time() - t0

        val_str = ""
        if val_loader:
            val_loss = validate(model, val_loader, tokenizer, config)
            val_str = f" val_loss={val_loss:.4f}"
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {"model": model.state_dict(), "config": config.model_config},
                    os.path.join(config.output_dir, "best_model.pt"),
                )

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}{val_str} ({elapsed:.1f}s)")

        # 検証セットがない場合は毎エポックの最終モデルを best_model として保存
        if not val_loader:
            torch.save(
                {"model": model.state_dict(), "config": config.model_config},
                os.path.join(config.output_dir, "best_model.pt"),
            )

        if epoch % config.save_every == 0:
            torch.save(
                {"model": model.state_dict(), "config": config.model_config},
                os.path.join(config.output_dir, f"checkpoint_epoch{epoch}.pt"),
            )

    # 最終保存
    torch.save(
        {"model": model.state_dict(), "config": config.model_config},
        os.path.join(config.output_dir, "final_model.pt"),
    )
    print(f"Training complete. Model saved to {config.output_dir}")
    return model


def main():
    parser = argparse.ArgumentParser(description="KOTOWAKE モデル訓練")
    parser.add_argument("--data_dir", default="./data", help="データディレクトリ")
    parser.add_argument("--output_dir", default="./checkpoints", help="出力ディレクトリ")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--vocab_size", type=int, default=8000)
    parser.add_argument("--size", choices=["small", "medium", "base"], default="small")
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--decoder_input_dropout", type=float, default=0.0)
    args = parser.parse_args()

    config = TrainConfig(
        data_path=os.path.join(args.data_dir, "train.jsonl"),
        val_path=os.path.join(args.data_dir, "val.jsonl"),
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        vocab_size=args.vocab_size,
        log_every=args.log_every,
        save_every=args.save_every,
        decoder_input_dropout=args.decoder_input_dropout,
        model_config={
            "small": KotowakeConfig.small(),
            "medium": KotowakeConfig.medium(),
            "base": KotowakeConfig.base(),
        }[args.size],
    )

    train(config)


if __name__ == "__main__":
    main()
