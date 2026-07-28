"""ゼロ代名詞（項の省略）の補完を固定する。

CLAUDE.md §2.2:「主語・目的語の省略（ゼロ代名詞）→ 未束縛変数 → 不足前提」。
省略は欠陥ではなく日本語の通常の姿である。文脈が項を決めているなら、
文書内の証拠だけで埋められる。
"""

from kotowake.nlp.converter import natural_to_jir


class TestQuestionsWithNoRolesAtAll:
    """「〜した。〜したのか？」の後半には項が一つも無い。"""

    def test_the_subject_and_object_come_from_the_statement(self):
        out = natural_to_jir("杉本が品質記録を確認した。確認したのか？")
        assert "質問" in out
        question = [x for x in out.splitlines() if x.startswith("質問")][0]
        assert "主体=杉本" in question
        assert "対象=品質記録" in question

    def test_it_works_across_a_negated_statement(self):
        out = natural_to_jir("内田は品質記録をチェックしてない。で、チェックしたのか？")
        question = [x for x in out.splitlines() if x.startswith("質問")][0]
        assert "主体=内田" in question and "対象=品質記録" in question

    def test_the_fact_keeps_its_own_truth_value(self):
        # 補完するのは役割だけである。真理値を引き継いだら別の主張になる。
        out = natural_to_jir("内田は品質記録をチェックしてない。で、チェックしたのか？")
        fact = [x for x in out.splitlines() if x.startswith("事実")][0]
        assert fact.endswith("= 偽")


class TestQuestionsThatAlreadyHaveRoles:
    """役割を持つ質問には触らない。

    無条件に補完すると凍結が 97 -> 93 に落ちる。gold が意図して役割を
    減らしている例を壊すからである。条件を「役割がゼロ」に絞ってある。
    """

    def test_a_question_with_its_own_subject_is_untouched(self):
        out = natural_to_jir("杉本が品質記録を確認した。前田は確認したか？")
        question = [x for x in out.splitlines() if x.startswith("質問")][0]
        assert "主体=前田" in question
        assert "主体=杉本" not in question

    def test_a_different_predicate_is_not_a_source(self):
        # 述語が違えば引き継がない。同じ述語であることが唯一の根拠である。
        out = natural_to_jir("杉本が品質記録を確認した。提出したのか？")
        question = [x for x in out.splitlines() if x.startswith("質問")][0]
        assert "品質記録" not in question or "確認" in question
