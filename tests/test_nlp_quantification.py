"""量化質問の言い回しを回帰テストとして固定する。

文型は docs/eval-set-phaseA-spec.md §5 L4 とその難所バリアントに準拠。
領域は文書が宣言した所属述語から取る。宣言が無ければ量化しない。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir

BASE = "太郎と花子は人だ。太郎は書類を提出した。"


def jir(text: str) -> str:
    return natural_to_jir(text)


def quantifier_line(text: str) -> str:
    return next(
        (x for x in jir(text).splitlines() if x.startswith("量化")), ""
    )


class TestExistential:
    @pytest.mark.parametrize(
        "question",
        ["誰かが提出したか？", "誰かしら提出したか？", "少なくとも1人は提出したか？"],
    )
    def test_existential(self, question):
        assert quantifier_line(BASE + question) == (
            "量化 Q4: 存在 ?X in 人: 提出する(主体=?X, 対象=書類) = 真"
        )


class TestUniversal:
    @pytest.mark.parametrize(
        "question",
        [
            "全員提出したか？",
            "全ての人が提出したか？",
            "一人残らず提出したか？",
            "もれなく提出したか？",
        ],
    )
    def test_universal(self, question):
        assert quantifier_line(BASE + question) == (
            "量化 Q4: 全称 ?X in 人: 提出する(主体=?X, 対象=書類) = 真"
        )

    def test_quantifier_word_is_not_part_of_the_predicate(self):
        # 「全員提出した」の 全員 はサ変名詞に連なるが述語の一部ではない。
        assert "全員提出する" not in jir(BASE + "全員提出したか？")


class TestNegativeUniversal:
    def test_daremo_is_universal_not_negated_existential(self):
        # 「誰も提出していない」は「全員が提出していない」であって
        # 「誰かが提出した」の否定ではない。
        assert quantifier_line(BASE + "誰も提出していないか？") == (
            "量化 Q4: 全称 ?X in 人: 提出する(主体=?X, 対象=書類) = 偽"
        )


class TestNoDomainNoQuantifier:
    def test_without_a_declared_domain_it_stays_a_question(self):
        # 範囲の無い量化は論理層で評価できない。通常の質問に留める。
        result = jir("太郎は書類を提出した。誰かが提出したか？")
        assert "量化" not in result
