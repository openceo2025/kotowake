"""規則ベース自然日本語 → JIR 変換（M2）。

CLAUDE.md §2.1, §2.2 に基づき、有限の規則表で書き切れる変換を実装する。
本質的に文脈依存なもの（省略補完・多義解消・未知述語正規化）は
小型 NN（M5+）に委ね、ここでは扱わない。
"""

from .converter import natural_to_jir

__all__ = ["natural_to_jir"]
