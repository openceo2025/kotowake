"""P4-100 — 入力 NN 層の A/B 比較基盤。

AGENTS.md §19.6 が指定する比較:

```text
A. 形態素優先トークナイザ + 小型 encoder / AST-slot heads
B. 日本語 BERT encoder + 制約付き AST/JIR 候補 ranker
```

**モデルより先に基盤を作る。** 両者に同一の候補集合・同一データ・
同一 seed・同一計算予算を与えなければ、出た差がモデルの差なのか
条件の差なのか分からない。

自由な JIR 文字列生成はしない。候補を生成し、順位づけ、
すべてを parser → validator → symbolic core へ通す。
"""

from .candidates import CandidateSet, generate_candidates, generate_typed_candidates
from .harness import ArmMetrics, evaluate_arm
from .scorers import CandidateScorer, RuleOnlyScorer

__all__ = [
    "ArmMetrics",
    "CandidateScorer",
    "CandidateSet",
    "RuleOnlyScorer",
    "evaluate_arm",
    "generate_candidates",
    "generate_typed_candidates",
]
