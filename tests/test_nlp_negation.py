"""否定が消えないことの回帰テスト。

CLAUDE.md §4: 「とは限らない」を否定に潰すこと、推定を確定に格上げすることは
このプロジェクトで最重度のバグである。その裏返しとして、**否定が黙って消える**
のも同じ重さの欠陥である。

2026-07-28 に実際に起きた: 「受領しなかった」の否定が split_suffix で
コア側に取り残され、接尾には「た」だけが残って 過去=真 と読まれていた。
真偽が静かに反転するので、テストで固定する。
"""

import pytest

from kotowake.logic.truth_values import TruthValue
from kotowake.nlp.converter import natural_to_jir
from kotowake.nlp.operator_stack import parse_operators, split_suffix
from kotowake.nlp.tokenizer import tokenize


def truth_of(text: str) -> TruthValue:
    tokens = [t for t in tokenize(text) if t.pos != "補助記号"]
    _core, suffix = split_suffix(tokens)
    return parse_operators(suffix).truth_result


def value_in_jir(text: str) -> str:
    line = natural_to_jir(text).splitlines()[0]
    return line.rsplit("=", 1)[1].strip()


class TestPastNegative:
    @pytest.mark.parametrize(
        "text",
        [
            "委託先は仕様書を受領しなかった",
            "配送員は伝票を回収しなかった",
            "審査部は稟議を差し戻さなかった",
        ],
    )
    def test_operator_is_negative(self, text):
        assert truth_of(text) is TruthValue.FALSE

    def test_jir_value_is_false(self):
        assert value_in_jir("委託先は仕様書を受領しなかった。") == "偽"

    def test_past_affirmative_is_unchanged(self):
        assert value_in_jir("委託先は仕様書を受領した。") == "真"


class TestPoliteNegative:
    @pytest.mark.parametrize(
        "text",
        [
            "担当医は所見を記載しておりません",
            "受付は予約を取り消しません",
            "経理担当は精算書を確認しませんでした",
        ],
    )
    def test_operator_is_negative(self, text):
        assert truth_of(text) is TruthValue.FALSE

    def test_jir_value_is_false(self):
        assert value_in_jir("担当医は所見を記載しておりません。") == "偽"

    def test_polite_affirmative_is_unchanged(self):
        assert value_in_jir("担当医は所見を記載しました。") == "真"


class TestWeakFormsAreNotCollapsed:
    """弱い表現を否定・確定へ潰さない（CLAUDE.md §4 の最重度バグ）。"""

    def test_toha_kagiranai_is_unknown(self):
        assert value_in_jir("試験官が答案を採点するとは限らない。") == "不明"

    def test_kamoshirenai_is_presumed_true(self):
        assert value_in_jir("園長は名簿を紛失したかもしれない。") == "推定真"

    def test_wake_dewa_nai_is_false(self):
        assert value_in_jir("委員が議案を否決したわけではない。") == "偽"

    def test_double_negation_is_true(self):
        assert value_in_jir("警備主任が扉を封鎖しなかったわけではない。") == "真"

    def test_negation_of_unknown_stays_unknown(self):
        # 「Aではないとは限らない」も不明のまま（二重の弱化）
        assert value_in_jir("担当が承認しないとは限らない。") == "不明"


class TestSuffixBoundary:
    """否定の助動詞が接尾領域に入ること（コアに取り残さない）。"""

    def test_negation_is_in_the_suffix_not_the_core(self):
        tokens = [t for t in tokenize("委託先は仕様書を受領しなかった") if t.pos != "補助記号"]
        core, suffix = split_suffix(tokens)
        assert any(t.normalized == "ない" for t in suffix)
        assert not any(t.normalized == "ない" for t in core)

    def test_polite_negation_is_in_the_suffix(self):
        tokens = [t for t in tokenize("所見を記載しておりません") if t.pos != "補助記号"]
        _core, suffix = split_suffix(tokens)
        assert suffix, "接尾が空だと否定が演算子解析に届かない"
        assert parse_operators(suffix).truth_result is TruthValue.FALSE
