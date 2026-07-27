"""G4/G6: 返答ターンの解析。

述語も役割も推定しない。問いから継承する前提で、真理値だけを読む。

最重要の制約（CLAUDE.md §4）:
  「分からない」を偽に潰さない。「とは限らない」を否定に潰さない。
"""

import pytest

from kotowake.logic.truth_values import TruthValue as TV
from kotowake.nlp.response_turn import normalize, parse_response


def value_of(text: str):
    reading = parse_response(text)
    return reading.value if reading else None


class TestAffirmative:
    @pytest.mark.parametrize(
        "text",
        ["はい", "ええ", "うん", "そうです", "その通り", "もちろん", "はい。", "はい！"],
    )
    def test_bare_affirmatives(self, text):
        assert value_of(text) is TV.TRUE

    @pytest.mark.parametrize(
        "text", ["あるよ", "あります", "在庫はあるよ", "済んでます", "もう済んでる", "完了しました"]
    )
    def test_content_affirmatives(self, text):
        assert value_of(text) is TV.TRUE


class TestNegative:
    @pytest.mark.parametrize(
        "text", ["いいえ", "いや", "ううん", "違います", "ありません", "ない", "まだです"]
    )
    def test_bare_negatives(self, text):
        assert value_of(text) is TV.FALSE

    @pytest.mark.parametrize(
        "text", ["支払いはまだです", "済んでいません", "していない", "在庫はありません"]
    )
    def test_content_negatives(self, text):
        assert value_of(text) is TV.FALSE


class TestNeverCollapseUnknown:
    """このプロジェクトで最重度のバグを踏まないこと。"""

    @pytest.mark.parametrize(
        "text",
        [
            "わからない",
            "分からない",
            "不明です",
            "どちらとも言えない",
            "まだ確認していない",
            "未確認です",
        ],
    )
    def test_unknown_stays_unknown(self, text):
        assert value_of(text) is TV.UNKNOWN

    @pytest.mark.parametrize("text", ["とは限らない", "そうとは限らない", "断言できない"])
    def test_not_necessarily_is_unknown_not_false(self, text):
        assert value_of(text) is TV.UNKNOWN
        assert value_of(text) is not TV.FALSE

    def test_unknown_is_not_assertable(self):
        reading = parse_response("わからない")
        assert reading is not None
        assert not reading.assertable

    def test_definite_is_assertable(self):
        for text in ("はい", "いいえ"):
            reading = parse_response(text)
            assert reading is not None
            assert reading.assertable


class TestPresumption:
    @pytest.mark.parametrize(
        "text", ["たぶんそう", "かもしれない", "に違いない", "はずです", "そう思います", "でしょう"]
    )
    def test_weak_affirmatives_are_presumed_true(self, text):
        assert value_of(text) is TV.PRESUMED_TRUE

    @pytest.mark.parametrize("text", ["ないかもしれない", "ないと思う", "ないはずです"])
    def test_weak_negatives_are_presumed_false(self, text):
        assert value_of(text) is TV.PRESUMED_FALSE

    def test_presumption_is_not_promoted_to_definite(self):
        assert value_of("かもしれない") is not TV.TRUE
        assert value_of("ないかもしれない") is not TV.FALSE

    def test_presumed_is_assertable(self):
        reading = parse_response("かもしれない")
        assert reading is not None
        assert reading.assertable


class TestOrdering:
    """弱い表現は素朴な否定判定より先に照合されなければならない。"""

    def test_not_necessarily_beats_plain_negation(self):
        # 「とは限らない」は「ない」を含むが、偽ではなく不明
        assert value_of("とは限らない") is TV.UNKNOWN

    def test_negative_presumption_beats_plain_negation(self):
        assert value_of("ないかもしれない") is TV.PRESUMED_FALSE

    def test_negative_presumption_beats_positive_presumption(self):
        # 「ないと思う」は「と思う」を含むが推定偽
        assert value_of("ないと思う") is TV.PRESUMED_FALSE

    def test_unchecked_beats_plain_negation(self):
        # 「確認していない」は「していない」を含むが、認識状態の報告なので不明側
        assert value_of("まだ確認していない") is TV.UNKNOWN

    def test_negated_agreement(self):
        assert value_of("そうではない") is TV.FALSE


class TestUnreadable:
    @pytest.mark.parametrize("text", ["", "   ", "。", "こんにちは", "それで？"])
    def test_returns_none(self, text):
        assert parse_response(text) is None

    def test_none_means_do_not_assert(self):
        # 読めないものは事実にしない（fail closed）
        assert parse_response("よろしくお願いします") is None


class TestNormalize:
    def test_full_width_and_spaces(self):
        assert normalize("　は　い　。") == "はい"

    def test_trailing_punctuation_removed(self):
        assert normalize("はい！！") == "はい"

    def test_does_not_strip_meaningful_morphemes(self):
        assert "ない" in normalize("ありません、ない。")


class TestReadingMetadata:
    def test_records_what_matched(self):
        reading = parse_response("もう済んでるよ")
        assert reading is not None
        assert reading.matched
        assert reading.reason
        assert str(reading.value) in reading.describe()
