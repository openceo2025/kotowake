"""VSA 類似度を ranker の model_score へ供給する層。

`v2.ranker.Candidate.model_score` は元から用意されていた空きフックである。
このモジュールはそこに注ぐ値を作る。ranker の重み体系や既存特徴は変更しない。

**この signal は真理の権威ではない。** 候補の順位付けに寄与するだけであり、
真理割当・推論・矛盾解決には一切関与しない（AGENTS.md §19.3）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

from ..v2.ranker import Candidate, CandidateSet
from .codebook import Codebook
from .encode import AstEncoder
from .hyper import DEFAULT_DIMENSION, Vector, similarity


@dataclass
class VsaSignal:
    """共有 codebook 上で JIR 同士の構造類似度を測る。

    codebook を共有しないとベクトルが比較不能になるので、
    比較する対象はすべて同じインスタンスで符号化すること。
    """

    dimension: int = DEFAULT_DIMENSION
    encoder: AstEncoder | None = None
    compositional: bool = True

    def __post_init__(self) -> None:
        if self.encoder is None:
            self.encoder = AstEncoder(
                dimension=self.dimension,
                codebook=Codebook(
                    dimension=self.dimension, compositional=self.compositional
                ),
            )

    def encode(self, jir_text: str) -> Vector | None:
        """JIR を符号化する。パースできなければ None（fail closed）。"""
        assert self.encoder is not None
        try:
            return self.encoder.encode_jir(jir_text)
        except Exception:
            return None

    def similarity(self, a: str, b: str) -> float:
        """2つの JIR の構造類似度。パース不能なら 0.0。"""
        va, vb = self.encode(a), self.encode(b)
        if va is None or vb is None:
            return 0.0
        return similarity(va, vb)

    def rank_against(self, query_jir: str, pool: Sequence[str]) -> list[tuple[int, float]]:
        """query に近い順に pool の添字を返す。決定的（同点は添字順）。"""
        query = self.encode(query_jir)
        if query is None:
            return [(i, 0.0) for i in range(len(pool))]
        scored: list[tuple[int, float]] = []
        for index, text in enumerate(pool):
            vector = self.encode(text)
            scored.append((index, similarity(query, vector) if vector is not None else 0.0))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored


def attach_model_scores(
    candidate_set: CandidateSet,
    *,
    signal: VsaSignal | None = None,
    reference_jir: str = "",
) -> CandidateSet:
    """候補集合の model_score を VSA 類似度で埋める。

    `reference_jir` を省略すると `candidate_set.expected_jir` を使う。
    参照が無い場合は候補をそのまま返す（推測で埋めない）。
    """
    reference = reference_jir or candidate_set.expected_jir
    if not reference:
        return candidate_set

    signal = signal or VsaSignal()
    scored: list[Candidate] = []
    for candidate in candidate_set.candidates:
        scored.append(
            replace(candidate, model_score=signal.similarity(candidate.jir, reference))
        )
    return replace(candidate_set, candidates=tuple(scored))


def attach_model_scores_all(
    candidate_sets: Iterable[CandidateSet],
    *,
    signal: VsaSignal | None = None,
) -> list[CandidateSet]:
    """複数の候補集合に対して model_score を埋める。

    codebook は共有する（別々だとベクトルが比較不能になる）。
    """
    signal = signal or VsaSignal()
    return [attach_model_scores(cs, signal=signal) for cs in candidate_sets]
