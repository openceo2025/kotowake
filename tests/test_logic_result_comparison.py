"""論理結果の比較が採番に左右されないことを固定する。

以前は `query_id` を含めて等値比較していたため、`Q1` と `Q2` の違いだけで
不一致になっていた。calibration の 33.7% はその偽陰性と、
質問なし 400 件の空結果同士の一致が混ざった数字であり、論理性能ではない。
"""

from kotowake.evaluation.logic_result import (
    compare_logic_results,
    normalize_atom,
    query_multiset,
    summarize_logic_results,
)


def result(*queries):
    return {
        "queries": [
            {"query_id": qid, "atom": atom, "value": value}
            for qid, atom, value in queries
        ]
    }


ATOM = "点検する(主体=検査担当, 対象=設備記録)"
OTHER = "確認する(主体=検査担当, 対象=設備記録)"


class TestNumberingIsIgnored:
    def test_q1_and_q9_are_the_same_result(self):
        a = result(("Q1", ATOM, "真"))
        b = result(("Q9", ATOM, "真"))
        assert compare_logic_results(a, b).match

    def test_order_is_ignored(self):
        a = result(("Q1", ATOM, "真"), ("Q2", OTHER, "偽"))
        b = result(("Q7", OTHER, "偽"), ("Q3", ATOM, "真"))
        assert compare_logic_results(a, b).match

    def test_query_id_is_not_read_at_all(self):
        assert query_multiset(result(("Q1", ATOM, "真"))) == query_multiset(
            result(("Q99", ATOM, "真"))
        )


class TestRealDifferencesAreCaught:
    def test_a_different_atom_is_a_mismatch(self):
        comparison = compare_logic_results(
            result(("Q1", ATOM, "真")), result(("Q1", OTHER, "真"))
        )
        assert not comparison.match
        assert comparison.reason == "アトムが違う"

    def test_a_different_truth_value_is_a_mismatch(self):
        comparison = compare_logic_results(
            result(("Q1", ATOM, "真")), result(("Q1", ATOM, "偽"))
        )
        assert not comparison.match
        assert comparison.reason == "真理値が違う"

    def test_a_missing_query_is_a_mismatch(self):
        comparison = compare_logic_results(
            result(("Q1", ATOM, "真"), ("Q2", OTHER, "真")),
            result(("Q1", ATOM, "真")),
        )
        assert not comparison.match
        assert comparison.reason == "質問の結論が欠けている"

    def test_a_spurious_query_is_a_mismatch(self):
        comparison = compare_logic_results(
            result(("Q1", ATOM, "真")),
            result(("Q1", ATOM, "真"), ("Q2", OTHER, "真")),
        )
        assert not comparison.match
        assert comparison.reason == "余分な結論がある"

    def test_a_duplicate_count_difference_is_a_mismatch(self):
        # multiset で比べる。集合にすると重複数の差が消える。
        comparison = compare_logic_results(
            result(("Q1", ATOM, "真"), ("Q2", ATOM, "真")),
            result(("Q1", ATOM, "真")),
        )
        assert not comparison.match


class TestApplicability:
    """質問のない例は分母から外す。一致として数えない。"""

    def test_no_questions_means_not_applicable(self):
        comparison = compare_logic_results(result(), result())
        assert not comparison.applicable
        assert not comparison.match

    def test_the_denominator_excludes_them(self):
        summary = summarize_logic_results(
            [
                (result(), result()),
                (result(), result()),
                (result(("Q1", ATOM, "真")), result(("Q5", ATOM, "真"))),
            ]
        )
        assert summary.total == 3
        assert summary.applicable_count == 1
        assert summary.matched == 1
        assert summary.rate == 1.0

    def test_applicable_count_is_always_rendered(self):
        summary = summarize_logic_results([(result(), result())])
        assert "applicable_count" in summary.render()


class TestNormalisation:
    def test_width_and_spacing_are_folded(self):
        assert normalize_atom("点検する(主体=Ａ, 対象=Ｂ)") == normalize_atom(
            "点検する(主体=A,対象=B)"
        )

    def test_folding_does_not_merge_different_atoms(self):
        assert normalize_atom(ATOM) != normalize_atom(OTHER)
