"""複合助詞と敬称の扱いを固定する。

どちらも**有限の表で書き切れる**ので規則層の仕事である
（CLAUDE.md §2.1）。NN に渡してはならない。
"""

from kotowake.nlp.converter import natural_to_jir
from kotowake.nlp.particle_map import COMPOUND_NI_TO_ROLE, compound_ni_role


class TestCompoundNiParticles:
    """「〜について」「〜に関して」は「に」の多義ではなく複合助詞である。

    単独の「に」として読むと既定の 相手 に落ちる。訓練コーパス全体で
    679 件の捏造された 相手 が、この取りこぼしから出ていた。
    """

    def test_nitsuite_marks_the_object(self):
        out = natural_to_jir("安全管理表に関して原田が確認した。")
        assert "対象=安全管理表" in out
        assert "相手" not in out

    def test_nikanshite_marks_the_object(self):
        out = natural_to_jir("品質記録については杉本が確認した。")
        assert "対象=品質記録" in out
        assert "相手" not in out

    def test_nitaishite_marks_the_object(self):
        out = natural_to_jir("稟議書に対して横山が承認した。")
        assert "対象=稟議書" in out
        assert "相手" not in out

    def test_a_plain_dative_still_marks_the_recipient(self):
        # 複合助詞の表が、本来の「に」まで奪ってはならない。
        out = natural_to_jir("大田が藤田に稟議書を送付した。")
        assert "相手=藤田" in out

    def test_niyoru_is_left_to_the_passive_logic(self):
        # 「により」の役割は文の態で決まる。複合助詞の表で先取りすると
        # 受身の動作主判定を上書きしてしまう。
        assert compound_ni_role("因る") is None
        out = natural_to_jir("原田により品質記録が作成された。")
        assert "主体=原田" in out and "対象=品質記録" in out

    def test_the_table_uses_the_lemma_unidic_actually_returns(self):
        # 「について」の「つい」は漢字の「付く」ではなく ひらがなの「つく」。
        # 辞書が言う形を推測で書き換えると表が一件も引けない。
        assert "つく" in COMPOUND_NI_TO_ROLE
        assert "付く" not in COMPOUND_NI_TO_ROLE


class TestHonorifics:
    """「杉本さん」と「杉本」は同じ個体でなければならない。

    別アトムになれば、一方についての事実と他方についての質問が
    エンジンの中で結びつかない。採点ではなく論理の要請である。
    """

    def test_san_is_stripped_from_a_person(self):
        assert "主体=杉本" in natural_to_jir("杉本さんが稟議書を作成した。")

    def test_sama_is_stripped_from_a_person(self):
        assert "主体=山崎" in natural_to_jir("山崎様が品質記録を確認した。")

    def test_a_common_noun_keeps_its_ending(self):
        # 「お客様」の「様」は語の一部である。表層の後方一致で剥がすと
        # 「お客」という別語になる。直前が固有名詞のときだけ落とす。
        out = natural_to_jir("ご予約のお客様はご入場いただけます。")
        assert "お客様" in out
        assert "お客()" not in out

    def test_the_same_person_gets_the_same_atom(self):
        with_honorific = natural_to_jir("杉本さんが稟議書を作成した。")
        without = natural_to_jir("杉本が稟議書を作成した。")
        assert with_honorific == without
