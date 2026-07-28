"""語彙で条件を標示する言い回しと、総称文の受身形を回帰テストとして固定する。

条件は活用語尾だけでなく句でも標示される。「〜に限り」「〜をもって」
「〜て初めて」は、条件を名詞化して述べる日本語の標準的な形である。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestLexicalConditionMarkers:
    @pytest.mark.parametrize(
        "text, expected",
        [
            (
                "台風接近時に限って臨時休業とする。",
                "規則 R1: もし 台風接近() = 真 ならば 臨時休業() = 真",
            ),
            (
                "在庫が確保できて初めて受注を確定する。",
                "規則 R1: もし 在庫確保() = 真 ならば 確定する(対象=受注) = 真",
            ),
            (
                "鍵の返却をもって解約が成立する。",
                "規則 R1: もし 鍵返却() = 真 ならば 成立する(主体=解約) = 真",
            ),
        ],
    )
    def test_marker_makes_a_rule(self, text, expected):
        assert jir(text) == expected

    def test_formal_noun_is_dropped_from_the_condition(self):
        # 「者」は内容を担っていない。研修修了者 ではなく 研修修了。
        result = jir("研修を修了した者に限り、実務に就くことができる。")
        assert result.startswith("規則 R1: もし 研修修了() = 真 ならば")

    def test_marker_comma_is_not_a_clause_boundary(self):
        # 「〜に限り、」の 限り は連用形に見えるが条件標識の一部である。
        assert jir("研修を修了した者に限り、実務に就くことができる。").count("\n") == 0


class TestNoFalsePositives:
    def test_plain_fact_is_not_a_rule(self):
        assert (
            jir("太郎が花子に本を渡した。")
            == "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真"
        )

    def test_existing_conditionals_unchanged(self):
        assert jir("仕様変更がなければ納期短縮できる。") == (
            "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真"
        )
        assert jir("雨が降ったら試合は中止だ。") == (
            "規則 R1: もし 降る(主体=雨) = 真 ならば 中止(主体=試合) = 真"
        )


class TestPassiveGenericPromotion:
    """受身の総称文ではクラス名が対象格に立つ。"""

    def test_passive_generic(self):
        assert jir("継続契約は自動更新される。年間保守は継続契約だ。").splitlines() == [
            "規則 R1: もし 継続契約(主体=?X) = 真 ならば 自動更新する(対象=?X) = 真",
            "事実 F2: 継続契約(主体=年間保守) = 真",
        ]

    def test_variable_role_does_not_collide(self):
        # 対象 が既に埋まっているなら変数は主体に置く。
        # 「受ける(対象=?X, 対象=検疫)」のような壊れたアトムを作らない。
        result = jir("輸入品は検疫を受ける。生花は輸入品だ。")
        assert "もし 輸入品(主体=?X) = 真 ならば 受ける(主体=?X, 対象=検疫) = 真" in result

    def test_no_promotion_without_evidence(self):
        assert jir("継続契約は自動更新される。") == (
            "事実 F1: 自動更新する(対象=継続契約) = 真"
        )


class TestExistentialEventNoun:
    """「Xがある」の命題は X であって 有る ではない。"""

    def test_bare_existential(self):
        assert jir("落雷があった。") == "事実 F1: 落雷() = 真"

    def test_existential_with_source(self):
        # 出所を伴っても命題は事象名詞。残りの格はその引数へ持ち上げる。
        assert jir("経理部から通達がある。") == "事実 F1: 通達(起点=経理部) = 真"

    def test_existential_with_location(self):
        assert jir("憲法には納税の義務がある。") == "事実 F1: 義務(相手=憲法) = 真"

    def test_iru_is_not_folded(self):
        # 「いる」は所在の主張であって存在事象ではない。
        assert jir("太郎は席にいる。") == "事実 F1: 居る(主体=太郎, 相手=席) = 真"


class TestCompoundNounWithAdjectivalNoun:
    """形状詞 + 名詞 は複合名詞であって述語ではない。"""

    def test_kishoushu_stays_whole(self):
        assert jir("カワウソは希少種だ。") == "事実 F1: 希少種(主体=カワウソ) = 真"

    def test_class_matches_across_sentences(self):
        result = jir("希少種は捕獲が禁止される。カワウソは希少種だ。")
        assert "もし 希少種(主体=?X) = 真 ならば" in result
