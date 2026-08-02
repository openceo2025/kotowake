"""評価用の意味キーが、書き方の違いを意味差にしないことを固定する。

既存の `AstDocument.content_key()` は ast-family の算出に使われているので
壊さない。だが評価には使えない。

```text
命題の順序に依存    -> 「A(), B()」と「B(), A()」が別物
AND 条件の順序に依存 -> 「A かつ B」と「B かつ A」が別物
priority が規則 ID   -> 内容が同じでも R1/R2 の付き方で別物
```

順序も ID も書き方であって、論理の内容ではない。
"""

from kotowake.evaluation.semantic_key import (
    SEMANTIC_KEY_VERSION,
    semantic_key_of_jir,
    semantically_equal,
)
from kotowake.evaluation.v2 import evaluate_jir_prediction


class TestOrderIsNotSemantic:
    def test_fact_order_does_not_matter(self):
        a = "事実 F1: A() = 真\n事実 F2: B() = 真"
        b = "事実 F1: B() = 真\n事実 F2: A() = 真"
        assert semantically_equal(a, b)

    def test_and_condition_order_does_not_matter(self):
        a = "規則 R1: もし A() = 真 かつ B() = 真 ならば C() = 真"
        b = "規則 R1: もし B() = 真 かつ A() = 真 ならば C() = 真"
        assert semantically_equal(a, b)

    def test_role_order_does_not_matter(self):
        a = "事実 F1: 渡す(主体=太郎, 相手=花子) = 真"
        b = "事実 F1: 渡す(相手=花子, 主体=太郎) = 真"
        assert semantically_equal(a, b)

    def test_statement_ids_do_not_matter(self):
        a = "事実 F1: A() = 真"
        b = "事実 F7: A() = 真"
        assert semantically_equal(a, b)


class TestPriorityResolvesToRuleContent:
    """`R1 > R2` の R1/R2 は名前である。指している規則の内容で比べる。"""

    def test_the_same_priority_with_different_rule_ids_matches(self):
        a = (
            "規則 R1: もし A() = 真 ならば C() = 真\n"
            "例外 R2: もし B() = 真 ならば C() = 偽\n"
            "優先: R2 > R1"
        )
        b = (
            "規則 R5: もし A() = 真 ならば C() = 真\n"
            "例外 R9: もし B() = 真 ならば C() = 偽\n"
            "優先: R9 > R5"
        )
        assert semantically_equal(a, b)

    def test_reversing_the_priority_is_a_real_difference(self):
        a = (
            "規則 R1: もし A() = 真 ならば C() = 真\n"
            "例外 R2: もし B() = 真 ならば C() = 偽\n"
            "優先: R2 > R1"
        )
        b = (
            "規則 R1: もし A() = 真 ならば C() = 真\n"
            "例外 R2: もし B() = 真 ならば C() = 偽\n"
            "優先: R1 > R2"
        )
        assert not semantically_equal(a, b)


class TestRealDifferencesRemainDifferent:
    def test_a_different_predicate(self):
        assert not semantically_equal("事実 F1: A() = 真", "事実 F1: B() = 真")

    def test_a_different_truth_value(self):
        assert not semantically_equal("事実 F1: A() = 真", "事実 F1: A() = 偽")

    def test_a_different_role_value(self):
        assert not semantically_equal(
            "事実 F1: 渡す(主体=太郎) = 真", "事実 F1: 渡す(主体=花子) = 真"
        )

    def test_a_missing_statement(self):
        assert not semantically_equal(
            "事実 F1: A() = 真\n事実 F2: B() = 真", "事実 F1: A() = 真"
        )

    def test_duplicate_counts_are_kept(self):
        # 集合にすると「二度述べた」ことが消える。multiset で保つ。
        a = "事実 F1: A() = 真\n事実 F2: A() = 真"
        b = "事実 F1: A() = 真"
        assert not semantically_equal(a, b)


class TestVersioning:
    def test_the_key_carries_its_version(self):
        assert semantic_key_of_jir("事実 F1: A() = 真")[0] == SEMANTIC_KEY_VERSION


class TestEvaluateUsesTheSameKey:
    """`evaluate_jir_prediction` の content_match も同じ定義で動く。"""

    def test_reordered_facts_now_count_as_a_match(self):
        a = "事実 F1: A() = 真\n事実 F2: B() = 真"
        b = "事実 F1: B() = 真\n事実 F2: A() = 真"
        assert evaluate_jir_prediction(a, b).content_match

    def test_reordered_and_conditions_count_as_a_match(self):
        a = "規則 R1: もし A() = 真 かつ B() = 真 ならば C() = 真"
        b = "規則 R1: もし B() = 真 かつ A() = 真 ならば C() = 真"
        assert evaluate_jir_prediction(a, b).content_match

    def test_a_real_difference_still_fails(self):
        assert not evaluate_jir_prediction(
            "事実 F1: A() = 真", "事実 F1: A() = 偽"
        ).content_match


class TestPersistedFamiliesAreUntouched:
    """`AstDocument.content_key()` は変えていない。

    ast-family の算出がそこに依存しているので、変えれば保存済みの
    family ID が動き、コーパスの同一性が壊れる。
    """

    def test_content_key_still_depends_on_order(self):
        from kotowake.jir.ast import AstDocument

        a = AstDocument.from_jir_text("事実 F1: A() = 真\n事実 F2: B() = 真")
        b = AstDocument.from_jir_text("事実 F1: B() = 真\n事実 F2: A() = 真")
        # 意味キーでは一致するが、content_key は従来どおり順序を見る。
        assert semantic_key_of_jir("事実 F1: A() = 真\n事実 F2: B() = 真") == (
            semantic_key_of_jir("事実 F1: B() = 真\n事実 F2: A() = 真")
        )
        assert a.content_key() != b.content_key()

    def test_ast_family_ids_are_unchanged(self):
        from kotowake.v2.corpus.provenance import ast_family_id

        # 既存コーパスの family が動いていないこと。値そのものを固定する。
        assert ast_family_id("事実 F1: 確認する(主体=前田) = 真") == ast_family_id(
            "事実 F9: 確認する(主体=前田) = 真"
        )
