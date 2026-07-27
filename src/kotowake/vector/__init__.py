"""Vector Symbolic Architecture layer for KOTOWAKE (roadmap-v3 G2).

このパッケージは**真理の権威ではない**（AGENTS.md §19.3）。
候補の提案・順位付け・穴の同定に使ってよいが、
論理的否定・スコープ・役割・例外・証明をここで置き換えてはならない。

```text
やること      : 役割-値束縛、語順不変性、穴の同定、候補の類似度
やらないこと  : 推論、真理割当、例外解決、証明列の生成
```

依存は標準ライブラリのみ（複素数は Python 組込み）。
コア3パッケージ（jir/logic/dialogue）の純度は保たれる。
"""

from .codebook import Codebook, Recall
from .encode import (
    KEY_MODALITY,
    KEY_PREDICATE,
    KEY_TRUTH,
    STRUCTURAL_KEYS,
    AstEncoder,
    encode_jir,
)
from .hyper import (
    DEFAULT_DIMENSION,
    Vector,
    bind,
    bundle,
    identity,
    inverse,
    magnitude,
    noise_floor,
    similarity,
    symbol_vector,
    unbind,
    zero,
)

__all__ = [
    "DEFAULT_DIMENSION",
    "Vector",
    "bind",
    "bundle",
    "identity",
    "inverse",
    "magnitude",
    "noise_floor",
    "similarity",
    "symbol_vector",
    "unbind",
    "zero",
    "Codebook",
    "Recall",
    "AstEncoder",
    "encode_jir",
    "KEY_PREDICATE",
    "KEY_TRUTH",
    "KEY_MODALITY",
    "STRUCTURAL_KEYS",
]
