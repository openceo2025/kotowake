"""連用中止法の節分割を回帰テストとして固定する。

「会費は納付済で、停止処分は受けていない」は二つの命題である。
分割しないと 受ける(主体=会費, 場所=納付済, 対象=停止処分) という
一つのアトムに潰れ、どちらの命題も失われる。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestCoordinateClauseSplit:
    def test_copula_conjunctive_de(self):
        assert jir("会費は納付済で、停止処分は受けていない。").splitlines() == [
            "事実 F1: 納付済() = 真",
            "事実 F2: 受ける(主体=停止処分) = 偽",
        ]

    def test_verb_renyou(self):
        assert len(jir("測定は済み、再測定は不要だ。").splitlines()) == 2

    def test_adjective_renyou(self):
        assert jir("欠品はなく、悪天候である。").splitlines() == [
            "事実 F1: 欠品() = 偽",
            "事実 F2: 悪天候() = 真",
        ]

    def test_suru_renyou(self):
        assert len(jir("検査に合格し、表示不備がある。").splitlines()) == 2


class TestSplitGuards:
    """切ってはならない読点。"""

    def test_conjunctive_condition_is_not_split(self):
        # 「かつ」は連言条件の区切り。ここで切ると規則が二文に割れる。
        result = jir("原本が揃い、かつ手数料が納付されていれば受理する。")
        assert result.startswith("規則 R1:")
        assert "事実" not in result

    def test_quantity_declaration_is_not_split(self):
        # 制約質問が消費する量の宣言であって、二つの命題ではない。
        result = jir("実測値は48で、上限は50である。実測値は上限以下か？")
        assert "事実 F1: 実測値(値=48) = 真" in result

    def test_quantity_with_counter_suffix_is_not_split(self):
        # 助数詞「円」を挟んでも量の宣言であることは変わらない。
        # （述語名が桁区切りで割れるのは別の既知バグ。ここでは行数だけを見る。）
        result = jir("契約額は10,000円で、決裁上限は50000円である。契約額は上限以下か？")
        assert len([x for x in result.splitlines() if x.startswith("事実")]) == 2

    def test_comitative_list_is_not_split(self):
        assert jir("太郎と花子は行く。") == "事実 F1: 行く(主体=花子, 共同=太郎) = 真"

    def test_single_clause_unaffected(self):
        assert (
            jir("太郎が花子に本を渡した。")
            == "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真"
        )
