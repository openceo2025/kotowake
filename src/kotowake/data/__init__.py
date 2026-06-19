"""合成データ生成（M4）。

CLAUDE.md §2.7 段階1: 論理エンジン + テンプレートで JIR → 自然文を生成。
自己整合フィルタを通し、一貫性のある 自然文↔JIR ペアを生成する。
"""

from .generator import generate_dataset, generate_jir_natural_pairs

__all__ = ["generate_dataset", "generate_jir_natural_pairs"]
