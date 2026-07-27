"""排他焦点（限定）と領域宣言を回帰テストとして固定する。

「入室したのは太郎だけだ」は「太郎が入室した」に加えて
**領域内で太郎以外は入室していない**と主張している。事実にすると
「花子は入室したか」が不明のままになる。JIR では 限定 行がこれを受ける。

文型は docs/eval-set-phaseA-spec.md §5 L4 に準拠。凍結セットは参照していない。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestCleftExhaustiveFocus:
    """分裂文 + だけ/のみ。"""

    def test_spec_canonical_form(self):
        assert jir("太郎と花子は人だ。入室したのは太郎だけだ。花子は入室したか？").splitlines() == [
            "事実 F1: 人(主体=太郎) = 真",
            "事実 F2: 人(主体=花子) = 真",
            "限定 F3: 入室する(主体=太郎) = 真 only 主体 in 人",
            "質問 Q4: 入室する(主体=花子) = ?",
        ]

    def test_object_role_survives(self):
        result = jir("柏原と槙野は監査員である。帳簿を閲覧したのは柏原だけである。槙野は閲覧したか？")
        assert "限定 F3: 閲覧する(主体=柏原, 対象=帳簿) = 真 only 主体 in 監査員" in result

    def test_passive_focus_lands_on_object(self):
        result = jir("東棟と西棟は対象棟である。改修されたのは東棟のみである。西棟は改修されたか？")
        assert "限定 F3: 改修する(対象=東棟) = 真 only 対象 in 対象棟" in result

    def test_cleft_without_exhaustive_particle_is_a_fact(self):
        assert jir("帳簿を閲覧したのは柏原だ。") == "事実 F1: 閲覧する(主体=柏原, 対象=帳簿) = 真"

    def test_no_domain_evidence_falls_back_to_fact(self):
        # 領域を宣言する文が無ければ 限定 にはできない。事実に落とす。
        assert jir("帳簿を閲覧したのは柏原だけである。") == (
            "事実 F1: 閲覧する(主体=柏原, 対象=帳簿) = 真"
        )


class TestArgumentExhaustiveFocus:
    """格に付いた だけ/のみ、および しか〜ない。"""

    def test_dake_on_nominative(self):
        result = jir("太郎と花子は人だ。太郎だけが入室した。花子は入室したか？")
        assert "限定 F3: 入室する(主体=太郎) = 真 only 主体 in 人" in result

    def test_nomi_on_nominative(self):
        result = jir("太郎と花子は人だ。太郎のみが入室した。花子は入室したか？")
        assert "限定 F3: 入室する(主体=太郎) = 真 only 主体 in 人" in result

    def test_shika_nai_keeps_positive_polarity(self):
        # しか〜ない の ない は補集合を否定する。太郎が出したことは含意される。
        # ここを 偽 のまま置くのは CLAUDE.md §4 の最重度のバグにあたる。
        result = jir("太郎と花子は人だ。太郎しか書類を出していない。花子は出したか？")
        assert "限定 F3: 出す(主体=太郎, 対象=書類) = 真 only 主体 in 人" in result


class TestDomainDeclaration:
    """領域を宣言する文。L4/L5 はここが崩れると全部崩れる。"""

    def test_polite_copula(self):
        result = jir("太郎と花子は人です。入室したのは太郎だけです。花子は入室しましたか？")
        assert "事実 F1: 人(主体=太郎) = 真" in result
        assert "事実 F2: 人(主体=花子) = 真" in result

    def test_past_polite_copula(self):
        result = jir("太郎と花子は監査員でした。閲覧したのは太郎だけでした。花子は閲覧したか？")
        assert "事実 F1: 監査員(主体=太郎) = 真" in result
        assert "限定 F3: 閲覧する(主体=太郎) = 真 only 主体 in 監査員" in result

    def test_comma_coordination(self):
        result = jir("柏原、槙野は監査員である。帳簿を閲覧したのは柏原だけである。槙野は閲覧したか？")
        assert "事実 F1: 監査員(主体=柏原) = 真" in result
        assert "事実 F2: 監査員(主体=槙野) = 真" in result

    def test_single_member_is_not_expanded(self):
        assert jir("太郎は人だ。") == "事実 F1: 人(主体=太郎) = 真"

    def test_existential_quantification_still_works(self):
        result = jir("太郎と花子は人だ。太郎は書類を出した。誰かが出したか？")
        assert "量化 Q4: 存在 ?X in 人: 出す(主体=?X, 対象=書類) = 真" in result


class TestElisionRestorationScope:
    """省略補完は事実と限定だけを書き換える。質問は参照元にとどめる。"""

    def test_question_is_a_source_not_a_target(self):
        # 質問アトムは述語の役割の証拠にはなるが、何を訊いたかは利用者が決めた。
        result = jir("柏原と槙野は監査員である。帳簿を閲覧したのは柏原だけである。槙野は閲覧したか？")
        assert "質問 Q4: 閲覧する(主体=槙野) = ?" in result
