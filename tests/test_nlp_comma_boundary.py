"""読点を名詞句の境界として扱うことを回帰テストとして固定する。

読点を補助記号として落としていたため、隣り合った二つの名詞句が
一つの値に融合していた。

    鍵、管理人に返したよ。 -> 返す(相手=鍵管理人)

読点は品詞が名詞ではないので、残しておけば名詞句を遡る走査が
そこで自然に止まる。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestCommaSeparatesNounPhrases:
    def test_two_phrases_do_not_fuse(self):
        assert jir("鍵、管理人に返したよ。") == "事実 F1: 返す(対象=鍵, 相手=管理人) = 真"

    def test_temporal_frame_does_not_fuse_with_subject(self):
        assert jir("昨日、養蜂家が来訪した。") == "事実 F1: 来訪する(主体=養蜂家) = 真"

    def test_three_roles_survive(self):
        assert (
            jir("先週、通訳が会議へ同行した。")
            == "事実 F1: 同行する(主体=通訳, 方向=会議) = 真"
        )


class TestFrontedBarePhrase:
    """口語で格助詞が落ちた文頭の名詞句。読点がその位置を示す。"""

    def test_bare_object(self):
        assert jir("資料、確認しました。") == "事実 F1: 確認する(対象=資料) = 真"

    def test_bare_object_with_other_roles(self):
        assert jir("鍵、管理人に返したよ。") == "事実 F1: 返す(対象=鍵, 相手=管理人) = 真"

    def test_adverbial_noun_is_not_an_argument(self):
        # 「昨日」は副詞可能。場面の設定であって項ではない。
        assert "対象=昨日" not in jir("昨日、養蜂家が来訪した。")

    def test_phrase_with_particle_uses_the_normal_path(self):
        assert (
            jir("太郎が花子に本を渡した。")
            == "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真"
        )
