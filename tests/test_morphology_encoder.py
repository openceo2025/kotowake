"""方式 A の形と、形態素境界の保証を固定する。

CLAUDE.md §2.7:「助詞・文末形態素が必ず単独トークンになることを最優先。
助詞が分断されるトークナイザは本プロジェクトでは欠陥である。」
"""

import pytest

torch = pytest.importorskip("torch")

from kotowake.models.morphology_encoder import (  # noqa: E402
    MorphologyEncoder,
    MorphologyEncoderConfig,
    MorphologyVocabulary,
)


class TestMorphologyBoundaries:
    def test_case_particles_stand_alone(self):
        tokens = MorphologyVocabulary.tokenize("太郎が花子に本を渡した。")
        for particle in ("が", "に", "を"):
            assert particle in tokens, f"助詞 {particle} が単独トークンでない"

    def test_the_sentence_final_negation_stands_alone(self):
        tokens = MorphologyVocabulary.tokenize("提出していない。")
        assert "ない" in tokens

    def test_a_conditional_marker_survives(self):
        tokens = MorphologyVocabulary.tokenize("在庫が尽きた場合は案内する。")
        assert "場合" in tokens


class TestVocabulary:
    def test_padding_and_unknown_are_reserved(self):
        vocabulary = MorphologyVocabulary.build(["太郎が来た。"])
        assert vocabulary.PAD == 0 and vocabulary.UNK == 1
        assert len(vocabulary) >= 3

    def test_encoding_pads_to_length(self):
        vocabulary = MorphologyVocabulary.build(["太郎が来た。"])
        assert len(vocabulary.encode("太郎が来た。", 16)) == 16

    def test_unknown_tokens_become_unk(self):
        vocabulary = MorphologyVocabulary.build(["太郎が来た。"])
        ids = vocabulary.encode("ゼブラが来た。", 16)
        assert vocabulary.UNK in ids


class TestEncoderShape:
    def _model(self):
        return MorphologyEncoder(
            MorphologyEncoderConfig(vocab_size=50, embed_dim=16, hidden_dim=24)
        ).eval()

    def test_score_returns_one_value_per_pair(self):
        model = self._model()
        query = torch.randint(2, 50, (3, 12))
        candidate = torch.randint(2, 50, (5, 6))
        out = model.score(query, query != 0, candidate, candidate != 0)
        assert out.shape == (3, 5)

    def test_vectors_are_normalised(self):
        model = self._model()
        ids = torch.randint(2, 50, (4, 10))
        norms = model.encode(ids, ids != 0).norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    def test_padding_does_not_change_the_answer(self):
        # padding を RNN に通すと長さで答えが動く。
        torch.manual_seed(0)
        model = self._model()
        ids = torch.randint(2, 50, (1, 8))
        padded = torch.cat([ids, torch.zeros(1, 10, dtype=torch.long)], dim=1)
        with torch.no_grad():
            a = model.encode(ids, ids != 0)
            b = model.encode(padded, padded != 0)
        assert torch.allclose(a, b, atol=1e-4)

    def test_the_contrastive_loss_is_finite(self):
        model = self._model()
        query = torch.randint(2, 50, (4, 12))
        candidate = torch.randint(2, 50, (4, 6))
        loss = model(query, query != 0, candidate, candidate != 0)
        assert torch.isfinite(loss) and loss.item() > 0
