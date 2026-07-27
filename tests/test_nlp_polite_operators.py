"""敬体の文末演算子を回帰テストとして固定する。

CLAUDE.md §4 の正準写像は平体でしか実装されていなかった。敬体では
否定辞が「ない」ではなく「ます」+「ず」になり、「〜に違いない」の 無い は
「〜に違いありません」で 有る に替わる。そのため

    測量士は基準点を移設したかもしれません。 -> 知れる(...) = 偽

のように、推定が否定に潰れていた。§4 がこのプロジェクトの最重度のバグと
呼ぶ現象そのものである。意味は平体と同じなので真理値・様相も同じにする。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestPoliteTruthValues:
    @pytest.mark.parametrize(
        "text, expected",
        [
            (
                "受付が予約を取り消したわけではありません。",
                "事実 F1: 取り消す(主体=受付, 対象=予約) = 偽",
            ),
            (
                "船長が航路を変更するとは限りません。",
                "事実 F1: 変更する(主体=船長, 対象=航路) = 不明",
            ),
            (
                "測量士は基準点を移設したかもしれません。",
                "事実 F1: 移設する(主体=測量士, 対象=基準点) = 推定真",
            ),
            (
                "鑑定人は真贋を判定したに違いありません。",
                "事実 F1: 判定する(主体=鑑定人, 対象=真贋) = 推定真",
            ),
        ],
    )
    def test_polite_form(self, text, expected):
        assert jir(text) == expected

    def test_toha_kagirimasen_is_not_false(self):
        # 「とは限らない」を否定に潰すのは §4 が禁じている。
        assert "= 偽" not in jir("船長が航路を変更するとは限りません。")

    def test_kamoshiremasen_is_not_false(self):
        assert "= 偽" not in jir("測量士は基準点を移設したかもしれません。")


class TestPoliteModality:
    @pytest.mark.parametrize(
        "text, expected",
        [
            (
                "加盟店は端末を交換することができます。",
                "事実 F1: 交換する(主体=加盟店, 対象=端末, 可能) = 真",
            ),
            (
                "運行管理者は点呼を記録しなければならない。",
                "事実 F1: 記録する(主体=運行管理者, 対象=点呼, 義務) = 真",
            ),
            (
                "運行管理者は点呼を記録しなければなりません。",
                "事実 F1: 記録する(主体=運行管理者, 対象=点呼, 義務) = 真",
            ),
            (
                "受験者は参考書を持ち込んではいけません。",
                "事実 F1: 持ち込む(主体=受験者, 対象=参考書, 禁止) = 真",
            ),
        ],
    )
    def test_modality(self, text, expected):
        assert jir(text) == expected

    def test_obligation_frame_is_not_a_rule(self):
        # 「なけれ」+「ば」は条件節に見えるが、義務の枠の一部である。
        assert "もし" not in jir("運行管理者は点呼を記録しなければならない。")


class TestPlainFormsUnaffected:
    """§4 の平体の写像が壊れていないこと。"""

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("太郎が本を渡したわけではない。", "事実 F1: 渡す(主体=太郎, 対象=本) = 偽"),
            (
                "次郎が申請を承認するとは限らない。",
                "事実 F1: 承認する(主体=次郎, 対象=申請) = 不明",
            ),
            ("部長は既に帰宅したかもしれない。", "事実 F1: 帰宅する(主体=部長) = 推定真"),
            ("荷物はもう届いたに違いない。", "事実 F1: 届く(主体=荷物) = 推定真"),
        ],
    )
    def test_plain_form(self, text, expected):
        assert jir(text) == expected

    def test_conditional_ba_still_works(self):
        assert jir("仕様変更がなければ納期短縮できる。") == (
            "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真"
        )
