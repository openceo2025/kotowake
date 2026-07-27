"""例外が続く事実の、既定規則への昇格を回帰テストとして固定する。

CLAUDE.md §2.2 は「は」のトピック文を全称ではなく例外を許す規則
（defeasible rule）として読むと定めている。文書内でその証拠になるのは、
**例外文が後続すること**そのものである。例外は前文の結論を継承するので、
前文が事実のままだと継承元が無く、例外そのものが落ちていた。

語彙辞書は使わない。判断材料は同一文書に例外があるかどうかだけ。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestPromotionWhenAnExceptionFollows:
    def test_reigai_toshite(self):
        assert jir("会員は割引を受けられる。例外として、セール期間中は受けられない。").splitlines() == [
            "規則 R1: もし 会員() = 真 ならば 受ける(対象=割引, 可能) = 真",
            "例外 R2: もし セール期間() = 真 ならば 受ける(対象=割引, 可能) = 偽",
        ]

    def test_tadashi(self):
        result = jir("ご予約のお客様はご入場いただけます。ただし開演後はご入場いただけません。")
        assert result.startswith("規則 R1: もし お客様() = 真 ならば")
        assert "例外 R2: もし 開演後() = 真 ならば" in result

    def test_exception_no_longer_warns(self):
        assert "警告" not in jir(
            "会員は割引を受けられる。例外として、セール期間中は受けられない。"
        )


class TestDefaultRuleMarker:
    """「原則として」は副詞句であって項ではない。"""

    def test_gensoku_toshite_is_not_an_argument(self):
        assert "共同=原則" not in jir("原則として立入を認める。")
        assert jir("原則として立入を認める。") == "事実 F1: 認める(対象=立入) = 真"

    def test_gensoku_with_exception_promotes(self):
        # 主体が無いので条件は対象が担う。
        assert jir("原則として立入を認める。一方で、粉じん作業中は認めない。").splitlines() == [
            "規則 R1: もし 立入() = 真 ならば 認める(対象=立入) = 真",
            "例外 R2: もし 粉じん作業() = 真 ならば 認める(対象=立入) = 偽",
        ]

    def test_toshite_as_a_real_role_is_kept(self):
        # 「として」が本当に役割を担う文は壊さない。
        assert jir("太郎は委員として出席した。") == (
            "事実 F1: 出席する(主体=太郎, 共同=委員) = 真"
        )


class TestNoPromotionWithoutAnException:
    def test_plain_topic_sentence_stays_a_fact(self):
        assert jir("会員は割引を受けられる。") == (
            "事実 F1: 受ける(主体=会員, 対象=割引, 可能) = 真"
        )

    def test_ordinary_fact_untouched(self):
        assert (
            jir("太郎が花子に本を渡した。")
            == "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真"
        )

    def test_existing_rule_is_not_replaced(self):
        # 継承元の規則が既に立っているなら、事実を昇格させる必要はない。
        assert jir("仕様変更がなければ短縮できる。ただし部品納入が遅れた場合は不可。").splitlines() == [
            "規則 R1: もし 仕様変更() = 偽 ならば 短縮(可能) = 真",
            "例外 R2: もし 遅れる(主体=部品納入) = 真 ならば 短縮(可能) = 偽",
        ]
