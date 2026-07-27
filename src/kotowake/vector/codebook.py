"""Cleanup memory — 逆束縛の結果を既知シンボルへ丸め戻す。

逆束縛は「目的の値 + 他項のノイズ」を返す。cleanup memory は既知シンボルの
辞書に対する最近傍探索でノイズを落とす。

**穴の同定はここで起きる。** 最近傍の類似度がクロストークの床に埋もれている、
あるいは2位との差（margin）が小さいとき、その役割は束縛されていない。
探索ではなく逆演算の失敗として穴が出る、というのが本レイヤの要点である。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .hyper import DEFAULT_DIMENSION, Vector, noise_floor, similarity, symbol_vector

# 既定の判定閾値。クロストークの床に対する倍率で決める。
# 床(D=1024) ≒ 0.031 なので、8倍 ≒ 0.25 を「束縛されている」の下限とする。
DEFAULT_FLOOR_MULTIPLE = 8.0

# 1位と2位の差がこれ未満なら、どのシンボルか決まらないとみなす。
DEFAULT_MARGIN = 0.05


@dataclass(frozen=True)
class Recall:
    """cleanup memory の照会結果。"""

    symbol: str = ""
    score: float = 0.0
    runner_up: str = ""
    runner_up_score: float = 0.0
    threshold: float = 0.0

    @property
    def margin(self) -> float:
        return self.score - self.runner_up_score

    @property
    def resolved(self) -> bool:
        """束縛されていると判定できるか。

        床を十分上回り、かつ2位との差がついていること。
        どちらかが欠ければ「穴」とみなす（fail closed）。
        """
        return (
            bool(self.symbol)
            and self.score >= self.threshold
            and self.margin >= DEFAULT_MARGIN
        )

    @property
    def is_hole(self) -> bool:
        return not self.resolved

    def describe(self) -> str:
        if not self.symbol:
            return "穴: 候補なし"
        if self.resolved:
            return f"{self.symbol} (類似 {self.score:.3f}, 差 {self.margin:.3f})"
        reason = "床未満" if self.score < self.threshold else "2位と接近"
        return (
            f"穴: {self.symbol} が最近傍だが確定できない"
            f"（{reason}: 類似 {self.score:.3f}, 差 {self.margin:.3f},"
            f" 閾値 {self.threshold:.3f}）"
        )


class Codebook:
    """既知シンボルの辞書。逆束縛の結果を丸め戻すのに使う。"""

    def __init__(
        self,
        symbols: Iterable[str] = (),
        *,
        dimension: int = DEFAULT_DIMENSION,
        floor_multiple: float = DEFAULT_FLOOR_MULTIPLE,
        compositional: bool = False,
    ) -> None:
        self.dimension = dimension
        self.compositional = compositional
        self.threshold = noise_floor(dimension) * floor_multiple
        self._vectors: dict[str, Vector] = {}
        for symbol in symbols:
            self.add(symbol)

    def add(self, symbol: str) -> Vector:
        vector = self._vectors.get(symbol)
        if vector is None:
            vector = symbol_vector(
                symbol, self.dimension, compositional=self.compositional
            )
            self._vectors[symbol] = vector
        return vector

    def extend(self, symbols: Iterable[str]) -> None:
        for symbol in symbols:
            self.add(symbol)

    def vector(self, symbol: str) -> Vector:
        return self.add(symbol)

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted(self._vectors))

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, symbol: str) -> bool:
        return symbol in self._vectors

    def recall(self, query: Vector, *, candidates: Iterable[str] | None = None) -> Recall:
        """最近傍のシンボルを返す。決定的（同スコアは辞書順で決める）。"""
        pool: Mapping[str, Vector]
        if candidates is None:
            pool = self._vectors
        else:
            pool = {s: self.vector(s) for s in candidates}
        if not pool:
            return Recall(threshold=self.threshold)

        scored = sorted(
            ((similarity(query, v), s) for s, v in pool.items()),
            key=lambda item: (-item[0], item[1]),
        )
        best_score, best_symbol = scored[0]
        runner_score, runner_symbol = (scored[1] if len(scored) > 1 else (0.0, ""))
        return Recall(
            symbol=best_symbol,
            score=best_score,
            runner_up=runner_symbol,
            runner_up_score=runner_score,
            threshold=self.threshold,
        )
