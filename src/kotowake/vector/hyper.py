"""Vector Symbolic Architecture core — 単位フェーザによる HRR。

docs/roadmap-v3.md G2。日本語の助詞が「値に作用する演算子」であるという構想を、
役割-値束縛 (role-filler binding) として実装する。

## 表現の選択

各シンボル（述語・役割・値）は D 次元の**単位フェーザ**列で表す。
すなわち各成分が `e^{iθ}`（絶対値1の複素数）である。

```text
束縛 bind(a,b)   : 成分ごとの複素乗算 = 位相の加算
逆束縛 unbind    : 共役との乗算 = 位相の減算
束ね bundle(...)  : 成分ごとの総和（重ね合わせ）
類似 similarity  : 正規化エルミート内積の実部
```

この選択の理由（単なる符号反転や要素積より強い点）:

```text
1. 厳密に可逆   : unbind(bind(a,b), a) == b が誤差なく成り立つ。
                  近似復号ではないので「穴」が本当に穴として出る。
2. ノルム保存   : 束縛は絶対値1を保つ。合成を重ねても確信度が壊れない。
3. 群をなす     : 位相の加算は可換群。文節の結合が代数として素直に書ける。
4. 標準ライブラリ: 複素数は Python 組込み。vector/ は依存を持たない。
```

## 語順自由は定理になる

束ねは成分ごとの総和であり、可換かつ結合的である。したがって

```text
bundle(bind(が,太郎), bind(を,本)) == bundle(bind(を,本), bind(が,太郎))
```

が**代数的に**成り立つ。日本語のスクランブリングは、束ね演算の可換性の
帰結として説明される。

実装上の注意: 浮動小数の加算は可換だが厳密には結合的でない。そこで `bundle`
は成分を正準順序で畳む（`_canonical_order`）。これにより

```text
同じ平坦な集合の順列        -> ビット一致（語順自由に必要なのはこれ）
入れ子の組み替え（結合則）  -> 1e-12 程度の丸め差が残る
```

となる。前者が保証されていれば、語順違いの入力は同一のベクトルになる。
"""

from __future__ import annotations

import cmath
import hashlib
import math
import random
from typing import Iterable, Sequence

# 既定次元。JIR 文書1件が束ねる役割-値対は多くても数十なので、
# 1024 あればクロストークの床（~1/sqrt(D) ≒ 0.031）に対して信号が十分立つ。
DEFAULT_DIMENSION = 1024

Vector = tuple[complex, ...]


def _seed_for(symbol: str) -> int:
    """シンボル名から決定的な乱数種を作る。

    組込み hash() は文字列に対しプロセスごとにランダム化されるため使わない
    （G1 で同じ理由から候補IDを sha256 にしたのと同じ判断）。
    """
    digest = hashlib.sha256(symbol.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def atomic_symbol_vector(symbol: str, dimension: int = DEFAULT_DIMENSION) -> Vector:
    """シンボルに対応する単位フェーザ列を決定的に生成する。

    同じ文字列からは、何度実行しても、どのプロセスでも同じベクトルが出る。
    表層が似ていても（「提出する」と「提出」）互いに直交する。
    """
    rng = random.Random(_seed_for(symbol))
    return tuple(
        cmath.exp(1j * rng.uniform(-math.pi, math.pi)) for _ in range(dimension)
    )


def normalize_phase(v: Vector) -> Vector:
    """各成分を絶対値1へ戻す（位相だけを残す）。

    束ねた結果を再び単位フェーザにするために使う。これにより
    「合成して作ったシンボル」も厳密に可逆な束縛の鍵として使える。
    """
    out = []
    for value in v:
        size = abs(value)
        out.append(value / size if size > 1e-12 else complex(1.0, 0.0))
    return tuple(out)


def character_ngrams(symbol: str, n: int = 2) -> tuple[str, ...]:
    """境界記号つきの文字 n-gram。短い語でも必ず1つ以上返す。"""
    padded = f"^{symbol}$"
    if len(padded) <= n:
        return (padded,)
    return tuple(padded[i : i + n] for i in range(len(padded) - n + 1))


def compositional_symbol_vector(
    symbol: str, dimension: int = DEFAULT_DIMENSION, *, n: int = 2
) -> Vector:
    """文字 n-gram から合成した単位フェーザ列。

    表層が似たシンボル（「提出する」と「提出」）が似たベクトルになる。
    表記ゆれ・活用差・未知述語の部分一致を拾うために使う。
    位相正規化するので、原子版と同じく厳密に可逆である。
    """
    grams = character_ngrams(symbol, n)
    accumulator = [complex(0.0, 0.0)] * dimension
    for gram in grams:
        for index, value in enumerate(atomic_symbol_vector(gram, dimension)):
            accumulator[index] += value
    return normalize_phase(tuple(accumulator))


def symbol_vector(
    symbol: str, dimension: int = DEFAULT_DIMENSION, *, compositional: bool = False
) -> Vector:
    """シンボルベクトルを作る。既定は原子版。

    `compositional=True` にすると文字 n-gram から合成し、表層類似を拾う。
    どちらも単位フェーザなので、束縛の性質は変わらない。
    """
    if compositional:
        return compositional_symbol_vector(symbol, dimension)
    return atomic_symbol_vector(symbol, dimension)


def identity(dimension: int = DEFAULT_DIMENSION) -> Vector:
    """束縛の単位元（全成分1）。bind(v, identity) == v。"""
    return tuple(complex(1.0, 0.0) for _ in range(dimension))


def zero(dimension: int = DEFAULT_DIMENSION) -> Vector:
    """束ねの単位元（全成分0）。bundle(v, zero) == v。"""
    return tuple(complex(0.0, 0.0) for _ in range(dimension))


def bind(a: Vector, b: Vector) -> Vector:
    """束縛 = 成分ごとの複素乗算（単位フェーザなら位相の加算）。

    可換・結合的で、単位フェーザに対しては絶対値1を保つ。
    """
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    return tuple(x * y for x, y in zip(a, b))


def inverse(v: Vector) -> Vector:
    """束縛の逆元。単位フェーザに対しては共役（位相の符号反転）。"""
    return tuple(x.conjugate() for x in v)


def unbind(composite: Vector, key: Vector) -> Vector:
    """逆束縛 = 鍵の逆元との束縛。

    `unbind(bind(a, b), a) == b` が単位フェーザに対して厳密に成り立つ。
    束ねられた合成ベクトルから引くと、目的の値＋他項のノイズが返る。
    ノイズしか返らない場合、その役割は束縛されていない = 穴である。
    """
    return bind(composite, inverse(key))


def _canonical_order(vectors: Sequence[Vector]) -> list[Vector]:
    """総和の順序を正準化する。

    束ねは数学的には可換だが、浮動小数の加算は厳密には結合的でない。
    語順違いの入力が**ビット一致**するようにするため、畳む順序を内容で固定する。
    """
    return sorted(vectors, key=lambda v: tuple((x.real, x.imag) for x in v))


def bundle(vectors: Iterable[Vector]) -> Vector:
    """束ね = 成分ごとの総和（重ね合わせ）。可換・結合的。

    語順自由（スクランブリング）はこの可換性の帰結である。
    """
    items = _canonical_order(list(vectors))
    if not items:
        return zero()
    dimension = len(items[0])
    accumulator = [complex(0.0, 0.0)] * dimension
    for vector in items:
        if len(vector) != dimension:
            raise ValueError(f"dimension mismatch: {len(vector)} vs {dimension}")
        for index, value in enumerate(vector):
            accumulator[index] += value
    return tuple(accumulator)


def magnitude(v: Vector) -> float:
    return math.sqrt(sum((x * x.conjugate()).real for x in v))


def similarity(a: Vector, b: Vector) -> float:
    """正規化エルミート内積の実部。[-1, 1]。

    無関係なシンボル同士では 0 付近（クロストークの床は概ね 1/sqrt(D)）、
    同一シンボルでは 1.0 になる。
    """
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    norm = magnitude(a) * magnitude(b)
    if norm == 0.0:
        return 0.0
    inner = sum((x * y.conjugate()).real for x, y in zip(a, b))
    return inner / norm


def noise_floor(dimension: int = DEFAULT_DIMENSION) -> float:
    """無関係なベクトル同士の期待類似度（クロストークの床）。

    ランダムな単位フェーザ列の内積は概ね 1/sqrt(D) のオーダーで揺らぐ。
    穴の判定閾値はこの床より十分上に置かなければならない。
    """
    return 1.0 / math.sqrt(dimension)
