"""小型モデル（M5: 自然日本語 ⇄ JIR 翻訳）。

CLAUDE.md §2: ニューラルネットワークは 0.1B〜0.3B の小型モデルに限定し、
役割を「自然日本語 ⇄ JIR の翻訳」だけに絞る。

CLAUDE.md §3.2: 依存はここに隔離（PyTorch）。コアは stdlib のみ。
"""

from .model import KotowakeConfig, KotowakeModel, count_parameters, create_model
from .tokenizer import MorphTokenizer, train_tokenizer, load_tokenizer

__all__ = [
    "KotowakeConfig",
    "KotowakeModel",
    "count_parameters",
    "create_model",
    "MorphTokenizer",
    "train_tokenizer",
    "load_tokenizer",
]
