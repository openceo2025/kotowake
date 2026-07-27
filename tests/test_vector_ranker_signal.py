"""G2 完了条件3: VSA 類似度を ranker.model_score へ注入する層のテスト。

`model_score` は元から空いていたフックであり、ranker の重み体系は変更していない。
この signal は真理の権威ではなく、順位付けに寄与するだけである。
"""

import pytest

from kotowake.v2.ranker import Candidate, CandidateSet, rank_candidate_set
from kotowake.vector.ranker_signal import (
    VsaSignal,
    attach_model_scores,
    attach_model_scores_all,
)

GOLD = "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真"
SCRAMBLED = "事実 F1: 渡す(対象=本, 相手=花子, 主体=太郎) = 真"
ROLE_SWAPPED = "事実 F1: 渡す(主体=花子, 対象=本, 相手=太郎) = 真"
WRONG_PREDICATE = "事実 F1: 受け取る(主体=太郎, 対象=本, 相手=花子) = 真"
UNRELATED = "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真"


def signal() -> VsaSignal:
    return VsaSignal(dimension=256)


class TestSimilarity:
    def test_identical_is_one(self):
        assert signal().similarity(GOLD, GOLD) == pytest.approx(1.0)

    def test_scrambled_is_identical(self):
        # 語順違いは同一ベクトル → 類似度 1.0
        assert signal().similarity(GOLD, SCRAMBLED) == pytest.approx(1.0)

    def test_role_swap_is_penalised(self):
        s = signal()
        assert s.similarity(GOLD, ROLE_SWAPPED) < 0.9

    def test_unrelated_is_low(self):
        s = signal()
        assert s.similarity(GOLD, UNRELATED) < s.similarity(GOLD, WRONG_PREDICATE)

    def test_unparseable_scores_zero(self):
        assert signal().similarity(GOLD, "これはJIRではない") == 0.0

    def test_symmetric(self):
        s = signal()
        assert s.similarity(GOLD, ROLE_SWAPPED) == pytest.approx(
            s.similarity(ROLE_SWAPPED, GOLD)
        )

    def test_deterministic(self):
        assert signal().similarity(GOLD, ROLE_SWAPPED) == signal().similarity(
            GOLD, ROLE_SWAPPED
        )


class TestRanking:
    def test_ranks_exact_match_first(self):
        pool = [UNRELATED, ROLE_SWAPPED, GOLD, WRONG_PREDICATE]
        ranked = signal().rank_against(GOLD, pool)
        assert ranked[0][0] == 2

    def test_unparseable_query_returns_flat_scores(self):
        ranked = signal().rank_against("壊れた入力", [GOLD, UNRELATED])
        assert all(score == 0.0 for _, score in ranked)

    def test_ties_break_by_index(self):
        ranked = signal().rank_against("壊れた入力", [GOLD, UNRELATED])
        assert [i for i, _ in ranked] == [0, 1]


class TestAttachModelScores:
    def _set(self) -> CandidateSet:
        return CandidateSet(
            example_id="e1",
            input="太郎が花子に本を渡した。",
            candidates=(
                Candidate("c1", GOLD),
                Candidate("c2", ROLE_SWAPPED),
                Candidate("c3", UNRELATED),
            ),
            expected_jir=GOLD,
        )

    def test_fills_the_empty_hook(self):
        # 注入前は model_score が空
        assert all(c.model_score is None for c in self._set().candidates)
        attached = attach_model_scores(self._set(), signal=signal())
        assert all(c.model_score is not None for c in attached.candidates)

    def test_scores_order_correctly(self):
        attached = attach_model_scores(self._set(), signal=signal())
        scores = {c.candidate_id: c.model_score for c in attached.candidates}
        assert scores["c1"] > scores["c2"] > scores["c3"]

    def test_no_reference_leaves_candidates_untouched(self):
        bare = CandidateSet("e1", "入力", (Candidate("c1", GOLD),), expected_jir="")
        assert attach_model_scores(bare, signal=signal()) == bare

    def test_explicit_reference_overrides_expected(self):
        attached = attach_model_scores(
            self._set(), signal=signal(), reference_jir=ROLE_SWAPPED
        )
        scores = {c.candidate_id: c.model_score for c in attached.candidates}
        assert scores["c2"] > scores["c1"]

    def test_shared_codebook_across_sets(self):
        sets = [self._set(), self._set()]
        attached = attach_model_scores_all(sets, signal=signal())
        assert attached[0].candidates[0].model_score == attached[1].candidates[0].model_score

    def test_ranker_consumes_the_score(self):
        """ranker が model_score を実際に読むことを確認する。"""
        attached = attach_model_scores(self._set(), signal=signal())
        result = rank_candidate_set(attached)
        assert result.best is not None
        assert result.best.model_score is not None
        assert result.best.candidate_id == "c1"

    def test_ranker_still_works_without_injection(self):
        # 注入は任意。既存経路を壊していないこと。
        result = rank_candidate_set(self._set())
        assert result.best is not None
        assert result.best.model_score is None


class TestNoAuthorityOverTruth:
    """AGENTS.md §19.3: ベクトル層は真理の権威にならない。"""

    def test_module_does_not_import_the_logic_engine(self):
        import inspect

        from kotowake.vector import codebook, encode, hyper, ranker_signal

        for module in (hyper, codebook, encode, ranker_signal):
            source = inspect.getsource(module)
            assert "logic.engine" not in source
            assert "infer(" not in source

    def test_vector_package_is_stdlib_only(self):
        import inspect

        from kotowake.vector import codebook, encode, hyper

        for module in (hyper, codebook):
            source = inspect.getsource(module)
            for forbidden in ("import numpy", "import torch", "import scipy"):
                assert forbidden not in source
