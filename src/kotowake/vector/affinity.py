"""不足前提の順序づけへ供給する構造的近さ（roadmap-v3 G5）。

`logic.inquiry.plan_inquiry` は情報利得で並べるが、論理的な利得が完全に
同点になることがある。そのときだけ、目標アトムとの**構造的近さ**を
最終タイブレークに使う。

```text
順位の決定要因（上から強い）
  1. 決定的か（どちらの仮定でも結論が定まる）
  2. 結論を定める仮定の数
  3. 未知次元の落ち幅
  4. 被覆（条件として現れる規則の数）
  5. 構造的近さ  ← ここだけがベクトル層
  6. アトム文字列（決定性のため）
```

**ベクトル層は真理の権威ではないどころか、順序の主因ですらない。**
論理側が完全に同点のときにだけ効く補助である。この位置づけを
広げてはならない（AGENTS.md §19.3）。

logic/ は標準ライブラリのみを保つため、logic 側はこのモジュールを
インポートしない。呼び出し側が `affinity=` として注入する。
"""

from __future__ import annotations

from ..jir.ast import AstAtom
from ..logic.atoms import Atom
from .codebook import Codebook
from .encode import AstEncoder
from .hyper import DEFAULT_DIMENSION, similarity


def make_atom_affinity(
    *, dimension: int = DEFAULT_DIMENSION, compositional: bool = True
):
    """`plan_inquiry(affinity=...)` に渡せる関数を作る。

    2つのアトムを役割-値束縛のベクトルへ写し、その類似度を返す。
    述語も役割も値も共通しないアトム同士は 0 付近になる。
    """
    encoder = AstEncoder(
        dimension=dimension,
        codebook=Codebook(dimension=dimension, compositional=compositional),
    )

    def affinity(premise: Atom, goal: Atom) -> float:
        try:
            a = encoder.encode_atom(AstAtom.from_atom(premise))
            b = encoder.encode_atom(AstAtom.from_atom(goal))
        except Exception:
            return 0.0
        return similarity(a, b)

    return affinity
