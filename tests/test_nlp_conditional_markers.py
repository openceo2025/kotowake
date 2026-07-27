"""条件標識の網羅を回帰テストとして固定する。

凍結セットの規則行のうち 36% は「そもそも規則として立っていない」ものだった。
原因は条件標識の取りこぼしであり、語彙の暗記ではなく標識表の欠落である。
凍結セットの gold は参照していない（差分の種類別件数だけを見た）。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestConditionalTo:
    """条件の「と」。接続助詞であることだけで格助詞の「と」と区別する。"""

    def test_to_makes_a_rule(self):
        assert (
            jir("部品が遅れると、納期は守れない。")
            == "規則 R1: もし 遅れる(主体=部品) = 真 ならば 守る(主体=納期) = 偽"
        )

    def test_to_with_positive_conclusion(self):
        assert (
            jir("湿度が下がると、木材は反ってしまう。")
            == "規則 R1: もし 下がる(主体=湿度) = 真 ならば 反る(主体=木材) = 真"
        )

    def test_comitative_to_is_not_a_condition(self):
        # 並列の「と」は格助詞。規則にしてはならない。
        assert jir("太郎と花子は行く。") == "事実 F1: 行く(主体=花子, 共同=太郎) = 真"

    def test_quotative_to_is_not_a_condition(self):
        # 引用の「と」も格助詞。
        assert "もし" not in jir("遅れると言った。")


class TestFormalNounConditionMarkers:
    """「次第」「限り」は 場合/とき と同じ形式名詞の条件標識である。"""

    def test_shidai(self):
        assert (
            jir("耐震診断が済み次第、改修に着手する。")
            == "規則 R1: もし 済む(主体=耐震診断) = 真 ならば 着手する(相手=改修) = 真"
        )

    def test_nai_kagiri_is_a_negated_condition(self):
        assert (
            jir("届出がなされない限り、営業は再開されない。")
            == "規則 R1: もし 届出() = 偽 ならば 再開する(対象=営業) = 偽"
        )


class TestExistingMarkersUnaffected:
    """既存の標識が壊れていないこと。"""

    def test_tara(self):
        assert (
            jir("雨が降ったら試合は中止だ。")
            == "規則 R1: もし 降る(主体=雨) = 真 ならば 中止(主体=試合) = 真"
        )

    def test_nakereba(self):
        assert (
            jir("仕様変更がなければ納期短縮できる。")
            == "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真"
        )
