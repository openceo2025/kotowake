"""G3: L2（例外）と L5（閉世界）、および完全文書の解析。

凍結セットの L1/L2 は「事実+規則+質問」の完全文書が主体である。
規則だけを取り出した短文とは別の壊れ方をするので、その形で固定する。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir


class TestExceptionConclusionInheritance:
    """「原則+ただし書き」— ただし書きは結論を省略する。"""

    def test_bare_impossibility_inherits_and_negates(self):
        # 「不可」は述語ではなく、前の規則の結論を否定せよという指示
        result = natural_to_jir("欠品がなければ当日出荷できる。ただし悪天候の場合は不可。")
        assert "例外 R2: もし 悪天候() = 真 ならば 当日出荷(可能) = 偽" in result
        assert "不可()" not in result

    def test_negated_conclusion_keeps_its_value(self):
        # 「認めない」の否定を捨てない
        result = natural_to_jir("検査に合格すれば出荷を認める。ただし表示不備がある場合は認めない。")
        assert "認める(対象=出荷) = 偽" in result

    def test_elided_object_is_inherited(self):
        # ただし書きの「認めない」に目的語は無いが、指すのは 認める(対象=出荷)
        result = natural_to_jir("検査に合格すれば出荷を認める。ただし表示不備がある場合は認めない。")
        assert "認める() = 偽" not in result

    def test_topic_condition_without_conditional_marker(self):
        # 「ただし停止処分中は利用できない」に条件標識は無い
        result = natural_to_jir("会費を納めれば施設を利用できる。ただし停止処分中は利用できない。")
        assert "もし 停止処分() = 真" in result
        assert "停止処分中は利用できない" not in result


class TestStateNounConditions:
    def test_existence_becomes_the_event_noun(self):
        # 「重複投薬がある場合」-> 重複投薬()。あり を述語名に足さない。
        result = natural_to_jir("処方が確認できれば調剤する。ただし重複投薬がある場合は調剤しない。")
        assert "もし 重複投薬() = 真" in result
        assert "重複投薬あり" not in result

    def test_sahen_compound_nominalisation(self):
        # 「検査に合格すれば」-> 検査合格()
        result = natural_to_jir("検査に合格すれば出荷を認める。")
        assert "もし 検査合格() = 真" in result

    def test_passive_sahen_condition(self):
        # 「補助金が交付されれば」-> 補助金交付()。受身の助動詞を述語にしない。
        result = natural_to_jir("補助金が交付されれば設備を更新する。")
        assert "もし 補助金交付() = 真" in result
        assert "れる(" not in result

    def test_existence_in_fact_position(self):
        # 「落雷があった」-> 落雷()。条件節と同じ扱い。
        result = natural_to_jir("落雷があった。")
        assert result == "事実 F1: 落雷() = 真"

    def test_occurrence_verb_in_fact_position(self):
        assert natural_to_jir("苦情が入った。") == "事実 F1: 苦情() = 真"


class TestPassiveTopic:
    def test_topic_of_a_passive_is_the_theme(self):
        # 「調査は開始されるか」の 調査 は開始する主体ではない
        result = natural_to_jir("調査は開始されるか？")
        assert "対象=調査" in result
        assert "主体=調査" not in result

    def test_active_topic_is_unchanged(self):
        result = natural_to_jir("佐藤は報告書を提出したか？")
        assert "主体=佐藤" in result


class TestCoordinatedFacts:
    def test_te_form_coordination_splits(self):
        # 「在庫はあり、与信超過ではない」は二つの命題
        result = natural_to_jir("在庫はあり、与信超過ではない。")
        lines = [l for l in result.splitlines() if l.startswith("事実")]
        assert len(lines) == 2
        assert any("= 真" in l for l in lines)
        assert any("= 偽" in l for l in lines)

    def test_contrastive_ga_splits(self):
        result = natural_to_jir("赤松は要件を満たしたが、黒木は満たしていない。")
        lines = [l for l in result.splitlines() if l.startswith("事実")]
        assert len(lines) == 2

    def test_elided_role_is_restored(self):
        # 後半の「満たしていない」に目的語は無いが、前半から補える
        result = natural_to_jir("赤松は要件を満たしたが、黒木は満たしていない。")
        assert "満たす(主体=黒木, 対象=要件) = 偽" in result

    def test_single_clause_is_unaffected(self):
        assert natural_to_jir("佐藤が報告書を提出した。") == (
            "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真"
        )


class TestClosedWorld:
    """L5: 明示的な閉世界宣言だけを受ける。"""

    def test_closure_declaration_becomes_a_closed_world_line(self):
        result = natural_to_jir(
            "柏原と槙野は監査員である。柏原は帳簿を閲覧した。"
            "閲覧はこの二名で閉じる。槙野は帳簿を閲覧したか？"
        )
        assert "閉世界 C1: 閲覧する(主体=?X, 対象=帳簿) in 監査員" in result

    def test_declaration_is_not_kept_as_a_fact(self):
        result = natural_to_jir(
            "柏原と槙野は監査員である。柏原は帳簿を閲覧した。閲覧はこの二名で閉じる。"
        )
        assert "閉じる(" not in result

    def test_no_closure_without_a_declaration(self):
        # 宣言が無ければ世界を閉じない。不明を偽に潰さないため。
        result = natural_to_jir(
            "柏原と槙野は監査員である。柏原は帳簿を閲覧した。槙野は帳簿を閲覧したか？"
        )
        assert "閉世界" not in result


class TestFullDocuments:
    """凍結と同じ形（事実+規則+質問）で通ること。"""

    @pytest.mark.parametrize(
        "text,expected_fragments",
        [
            (
                "苦情が入れば調査を開始する。苦情が入った。調査は開始されるか？",
                ["もし 苦情() = 真", "事実 F1: 苦情() = 真", "開始する(対象=調査) = ?"],
            ),
            (
                "検査に合格すれば出荷を認める。検査に合格した。出荷は認められるか？",
                ["もし 検査合格() = 真", "事実 F1: 検査合格() = 真", "認める(対象=出荷) = ?"],
            ),
            (
                "停電が起きれば発電機を稼働する。停電が起きた。発電機は稼働するか？",
                ["もし 停電() = 真", "事実 F1: 停電() = 真", "稼働する(対象=発電機) = ?"],
            ),
        ],
    )
    def test_document_shapes(self, text, expected_fragments):
        result = natural_to_jir(text)
        for fragment in expected_fragments:
            assert fragment in result, f"{fragment} not in\n{result}"

    def test_generic_rule_ids_are_well_formed(self):
        # 総称文の昇格が R総称1 のような不正なIDを作らないこと
        result = natural_to_jir("危険物は施錠保管する。過酸化物は危険物である。")
        assert "R総称" not in result

    def test_compound_sahen_predicate_is_kept_whole(self):
        # 「施錠保管する」を「保管する」に切り詰めない
        result = natural_to_jir("過酸化物を施錠保管した。")
        assert "施錠保管する" in result
