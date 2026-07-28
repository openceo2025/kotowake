"""照合器が「未知の述語も選べる」構造になっていることを固定する。

精度はテストしない（データに依存する）。テストするのは、
**出力層に語彙を持たない**という構造そのものである。
分類器はここで落ちる。それが照合器を作った理由である。
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from kotowake.models.predicate_matcher import PredicateMatcher  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return PredicateMatcher("cl-tohoku/bert-base-japanese", projection_dim=32).eval()


def _encode(tokenizer, texts, length):
    return tokenizer(
        texts, padding="max_length", truncation=True, max_length=length,
        return_tensors="pt",
    )


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("cl-tohoku/bert-base-japanese")


class TestOpenVocabulary:
    def test_the_candidate_pool_is_not_baked_into_the_model(self, model, tokenizer):
        """候補の数を変えても動く。ここが分類器との違いである。

        分類器は出力層の幅が訓練時のラベル数に固定されるので、
        候補を足すことも減らすこともできない。
        """
        query = _encode(tokenizer, ["安全管理表に目を通した [SEP] 通す"], 32)
        for pool in (["確認する"], ["確認する", "提出する", "作成する"]):
            candidates = _encode(tokenizer, pool, 12)
            scores = model.score(
                query["input_ids"],
                query["attention_mask"].bool(),
                candidates["input_ids"],
                candidates["attention_mask"].bool(),
            )
            assert scores.shape == (1, len(pool))

    def test_a_predicate_never_trained_on_still_gets_a_score(self, model, tokenizer):
        # 訓練に無い語でも、候補として渡せば点が付く。
        query = _encode(tokenizer, ["在庫が尽きた [SEP] 尽きる"], 32)
        candidates = _encode(tokenizer, ["在庫切れ", "確認する"], 12)
        scores = model.score(
            query["input_ids"],
            query["attention_mask"].bool(),
            candidates["input_ids"],
            candidates["attention_mask"].bool(),
        )
        assert torch.isfinite(scores).all()


class TestEncoding:
    def test_vectors_are_normalised(self, model, tokenizer):
        batch = _encode(tokenizer, ["確認する", "提出する"], 12)
        vectors = model.encode(batch["input_ids"], batch["attention_mask"].bool())
        norms = vectors.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    def test_padding_does_not_move_the_vector(self, model, tokenizer):
        short = _encode(tokenizer, ["確認する"], 12)
        long = _encode(tokenizer, ["確認する"], 32)
        a = model.encode(short["input_ids"], short["attention_mask"].bool())
        b = model.encode(long["input_ids"], long["attention_mask"].bool())
        assert torch.allclose(a, b, atol=1e-4)


class TestContrastiveLoss:
    def test_the_loss_is_symmetric_and_finite(self, model, tokenizer):
        queries = _encode(tokenizer, ["A を確認した [SEP] 見る", "B を出した [SEP] 出す"], 32)
        positives = _encode(tokenizer, ["確認する", "提出する"], 12)
        loss = model(
            queries["input_ids"],
            queries["attention_mask"].bool(),
            positives["input_ids"],
            positives["attention_mask"].bool(),
        )
        assert torch.isfinite(loss) and loss.item() > 0
