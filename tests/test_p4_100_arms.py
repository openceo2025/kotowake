"""A と B が同じ interface に乗り、保守的上書きが働くことを固定する。"""

import pytest

torch = pytest.importorskip("torch")

from kotowake.models.morphology_encoder import (  # noqa: E402
    MorphologyEncoder,
    MorphologyEncoderConfig,
    MorphologyVocabulary,
)
from kotowake.v2.p4_100.arms import ConservativeArm, morphology_arm  # noqa: E402
from kotowake.v2.p4_100.scorers import CandidateScorer  # noqa: E402

VALID_RULE = "事実 F1: 確認する(主体=前田, 対象=安全管理表) = 真"
BROKEN_RULE = "事実 F1: (((壊れた"
CANDIDATES = [VALID_RULE, "事実 F1: 提出する(主体=前田, 対象=安全管理表) = 真"]


@pytest.fixture(scope="module")
def arm_a():
    vocabulary = MorphologyVocabulary.build(
        ["前田は安全管理表に目を通した。", VALID_RULE, CANDIDATES[1]]
    )
    model = MorphologyEncoder(
        MorphologyEncoderConfig(vocab_size=len(vocabulary), embed_dim=16, hidden_dim=24)
    )
    return morphology_arm(model, vocabulary)


class TestInterface:
    def test_arm_a_satisfies_the_protocol(self, arm_a):
        assert isinstance(arm_a, CandidateScorer)

    def test_it_returns_one_score_per_candidate(self, arm_a):
        scores = arm_a.score("前田は安全管理表に目を通した。", CANDIDATES)
        assert len(scores) == len(CANDIDATES)

    def test_scores_are_finite(self, arm_a):
        for value in arm_a.score("前田は目を通した。", CANDIDATES):
            assert value == value and abs(value) < float("inf")


class TestConservativeOverride:
    """N5 の失敗を構造で防ぐ。valid な規則出力は NN に渡さない。"""

    def test_a_sound_rule_output_wins_regardless_of_the_model(self):
        class AlwaysPrefersSecond:
            name = "always-second"

            def score(self, sentence, candidates):
                return [0.0, 1.0]

        arm = ConservativeArm(AlwaysPrefersSecond())
        scores = arm.score("前田は確認した。", CANDIDATES)
        assert scores[0] > scores[1], "valid な規則出力が上書きされた"

    def test_the_model_is_consulted_when_the_rule_output_is_unsound(self):
        class AlwaysPrefersSecond:
            name = "always-second"

            def score(self, sentence, candidates):
                return [0.0, 1.0]

        arm = ConservativeArm(AlwaysPrefersSecond())
        scores = arm.score("前田は確認した。", [BROKEN_RULE, CANDIDATES[1]])
        assert scores[1] > scores[0], "規則層が壊れているのに譲らなかった"

    def test_an_empty_candidate_list_is_safe(self):
        class Never:
            name = "never"

            def score(self, sentence, candidates):
                raise AssertionError("呼ばれてはいけない")

        assert ConservativeArm(Never()).score("x", []) == []

    def test_the_name_records_what_it_wraps(self, arm_a):
        assert "conservative" in ConservativeArm(arm_a).name
        assert arm_a.name in ConservativeArm(arm_a).name
