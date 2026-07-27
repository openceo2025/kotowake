"""G5: 不足前提の順序づけ。

完了条件:
  1. 不足前提が2つ以上あるとき、情報利得順に並ぶ
  2. Trace に「なぜこの問いを先に選んだか」が残る
  3. 集合の完全性は記号エンジンが担保し、ベクトル層は順序のみを与える

加算性: 結論・真理値・矛盾解決を1つも変えないこと。
"""

import pytest

from kotowake.jir.parser import parse_document
from kotowake.logic.engine import infer
from kotowake.logic.inquiry import InquiryPlan, plan_inquiry
from kotowake.logic.trace import InquiryOrdering
from kotowake.logic.trace_schema import trace_to_records
from kotowake.logic.truth_values import TruthValue


def build(jir_text: str):
    document = parse_document(jir_text)
    facts, rules, priorities = document.to_logic()
    goal = document.queries[0].atom
    return goal, facts, rules, priorities


def plan(jir_text: str, **kwargs) -> InquiryPlan:
    goal, facts, rules, priorities = build(jir_text)
    return plan_inquiry(goal, facts, rules, priorities, **kwargs)


# 1つの規則が2条件を要求する。どちらも不明。
# 片方だけでは結論が出ないが、どちらも「偽なら結論が偽に定まる」わけではない。
TWO_CONDITIONS = """
規則 R1: もし 承認済(対象=書類)=真 かつ 支払済(対象=請求)=真 ならば 出荷可(対象=品)=真
質問 Q1: 出荷可(対象=品) = ?
"""

# 例外規則が単独で結論を決める。決定的な問いはそちら。
DECISIVE = """
規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真
例外 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽
質問 Q1: 納期短縮(可能) = ?
"""


class TestSetIsUnchanged:
    """完了条件3: 集合はエンジンのもの。順序だけを変える。"""

    def test_same_premises_as_the_engine(self):
        goal, facts, rules, priorities = build(TWO_CONDITIONS)
        engine_missing = infer(facts, rules, priorities).query(goal).missing
        ordered = plan_inquiry(goal, facts, rules, priorities).ordered_premises
        assert {str(m.atom) for m in engine_missing} == {str(m.atom) for m in ordered}
        assert len(engine_missing) == len(ordered)

    def test_no_premise_is_invented(self):
        p = plan(TWO_CONDITIONS)
        assert p.dimension == 2

    def test_empty_when_goal_is_determined(self):
        determined = """
        事実 F1: 出荷可(対象=品) = 真
        質問 Q1: 出荷可(対象=品) = ?
        """
        assert plan(determined).scores == ()
        assert plan(determined).first is None

    def test_conclusions_are_not_changed(self):
        """加算性: 順序づけを走らせても推論結果は同一。"""
        goal, facts, rules, priorities = build(DECISIVE)
        before = infer(facts, rules, priorities).query(goal)
        plan_inquiry(goal, facts, rules, priorities)
        after = infer(facts, rules, priorities).query(goal)
        assert before.value is after.value
        assert before.value is TruthValue.UNKNOWN
        assert [s.describe() for s in before.trace] == [s.describe() for s in after.trace]


class TestInformationGain:
    """完了条件1: 情報利得順に並ぶ。"""

    def test_decisive_premise_comes_first(self):
        p = plan(DECISIVE)
        assert p.dimension == 2
        first = p.first
        assert first is not None
        # 遅延=真 なら例外で偽、遅延=偽 でも…と両側を実際に試した結果で並ぶ
        assert first.decisive or first.one_sided

    def test_decisive_flag_means_both_hypotheses_determine(self):
        for score in plan(DECISIVE).scores:
            if score.decisive:
                assert all(h.determined for h in score.hypotheses)

    def test_hypotheses_are_actually_evaluated(self):
        p = plan(DECISIVE)
        for score in p.scores:
            assert len(score.hypotheses) == 2
            assert {str(h.assumed) for h in score.hypotheses} == {"真", "偽"}

    def test_ordering_is_by_sort_key(self):
        p = plan(TWO_CONDITIONS)
        keys = [s.sort_key for s in p.scores]
        assert keys == sorted(keys)

    def test_dimension_drop_is_recorded(self):
        for score in plan(TWO_CONDITIONS).scores:
            assert score.baseline_dimension == 2
            assert score.dimension_drop >= 0

    def test_best_drop_is_per_answer_not_a_sum(self):
        """利用者に示すのは「1つ答えたら何件減るか」でなければならない。"""
        for score in plan(TWO_CONDITIONS).scores:
            assert score.best_drop <= score.baseline_dimension
            assert score.best_drop * len(score.hypotheses) >= score.dimension_drop

    def test_decisive_premise_drops_the_whole_dimension(self):
        for score in plan(DECISIVE).scores:
            if score.decisive:
                assert score.best_drop == score.baseline_dimension

    def test_deterministic_across_runs(self):
        a = [str(s.atom) for s in plan(TWO_CONDITIONS).scores]
        b = [str(s.atom) for s in plan(TWO_CONDITIONS).scores]
        assert a == b

    def test_deterministic_regardless_of_statement_order(self):
        swapped = """
        規則 R1: もし 支払済(対象=請求)=真 かつ 承認済(対象=書類)=真 ならば 出荷可(対象=品)=真
        質問 Q1: 出荷可(対象=品) = ?
        """
        assert [str(s.atom) for s in plan(TWO_CONDITIONS).scores] == [
            str(s.atom) for s in plan(swapped).scores
        ]

    def test_single_premise_needs_no_ordering(self):
        one = """
        規則 R1: もし 承認済(対象=書類)=真 ならば 出荷可(対象=品)=真
        質問 Q1: 出荷可(対象=品) = ?
        """
        p = plan(one)
        assert p.dimension == 1
        assert p.first is not None
        # 単独で結論を定めるので decisive
        assert p.first.decisive or p.first.one_sided


class TestReasons:
    """完了条件2の半分: なぜその順位かを言葉にできる。"""

    def test_every_score_has_a_reason(self):
        for score in plan(TWO_CONDITIONS).scores:
            assert score.reason()

    def test_decisive_reason_mentions_both_sides(self):
        for score in plan(DECISIVE).scores:
            if score.decisive:
                assert "どちら" in score.reason()

    def test_hypothesis_describe_is_readable(self):
        score = plan(DECISIVE).scores[0]
        for h in score.hypotheses:
            assert "仮定" in h.describe()

    def test_plan_describe_lists_all_premises(self):
        text = plan(TWO_CONDITIONS).describe()
        assert "承認済" in text
        assert "支払済" in text
        assert "理由:" in text

    def test_empty_plan_describes_nothing(self):
        determined = """
        事実 F1: 出荷可(対象=品) = 真
        質問 Q1: 出荷可(対象=品) = ?
        """
        assert plan(determined).describe() == ""


class TestTrace:
    """完了条件2: Trace に順序づけの根拠が残る。"""

    def test_produces_a_trace_step(self):
        step = plan(TWO_CONDITIONS).to_trace_step()
        assert isinstance(step, InquiryOrdering)
        assert step.dimension == 2
        assert len(step.ordered) == 2

    def test_trace_step_describes_why(self):
        text = plan(TWO_CONDITIONS).to_trace_step().describe()
        assert "問いの順序づけ" in text
        for score in plan(TWO_CONDITIONS).scores:
            assert str(score.atom) in text

    def test_trace_step_serialises(self):
        records = trace_to_records((plan(TWO_CONDITIONS).to_trace_step(),))
        assert len(records) == 1
        record = records[0]
        assert record.kind == "inquiry_ordering"
        assert "dimension=2" in record.reason
        assert len(record.used) == 2
        payload = record.to_jsonable()
        assert payload["kind"] == "inquiry_ordering"
        assert payload["used"]

    def test_not_emitted_by_the_default_query_path(self):
        """既定の推論では出ない。既存 Trace はバイト一致のまま。"""
        goal, facts, rules, priorities = build(DECISIVE)
        result = infer(facts, rules, priorities).query(goal)
        assert not any(isinstance(s, InquiryOrdering) for s in result.trace)


class TestAffinityIsSubordinate:
    """完了条件3: ベクトル層は順序の補助であって主因ではない。"""

    def test_affinity_defaults_to_zero(self):
        for score in plan(TWO_CONDITIONS).scores:
            assert score.affinity == 0.0

    def test_affinity_is_recorded_when_supplied(self):
        p = plan(TWO_CONDITIONS, affinity=lambda premise, goal: 0.5)
        for score in p.scores:
            assert score.affinity == 0.5

    def test_affinity_cannot_outrank_decisiveness(self):
        # 決定的でない前提に高い近さを与えても、決定的な前提より前には出ない
        def biased(premise, goal):
            return 0.0 if "遅延" in str(premise) else 1.0

        p = plan(DECISIVE, affinity=biased)
        decisive = [s for s in p.scores if s.decisive]
        if decisive:
            assert p.scores[0].decisive

    def test_affinity_breaks_ties_only(self):
        base = [str(s.atom) for s in plan(TWO_CONDITIONS).scores]
        biased = [
            str(s.atom)
            for s in plan(
                TWO_CONDITIONS,
                affinity=lambda p_, g: 1.0 if "支払済" in str(p_) else 0.0,
            ).scores
        ]
        # 2条件は論理的に同点なので、近さで順序が変わりうる
        assert set(base) == set(biased)
        assert biased[0] == "支払済(対象=請求)"

    def test_logic_package_does_not_import_the_vector_layer(self):
        import inspect

        from kotowake.logic import inquiry

        source = inspect.getsource(inquiry)
        assert "from ..vector" not in source
        assert "import numpy" not in source


class TestVectorAffinityAdapter:
    def test_similar_atoms_score_higher(self):
        from kotowake.logic.atoms import Atom
        from kotowake.vector.affinity import make_atom_affinity

        affinity = make_atom_affinity(dimension=256)
        goal = Atom.make("出荷可", {"対象": "品"})
        near = Atom.make("出荷可", {"対象": "部品"})
        far = Atom.make("承認済", {"対象": "書類"})
        assert affinity(near, goal) > affinity(far, goal)

    def test_identical_atom_scores_one(self):
        from kotowake.logic.atoms import Atom
        from kotowake.vector.affinity import make_atom_affinity

        affinity = make_atom_affinity(dimension=256)
        goal = Atom.make("出荷可", {"対象": "品"})
        assert affinity(goal, goal) == pytest.approx(1.0)

    def test_plugs_into_plan_inquiry(self):
        from kotowake.vector.affinity import make_atom_affinity

        p = plan(TWO_CONDITIONS, affinity=make_atom_affinity(dimension=256))
        assert p.dimension == 2
        assert all(s.affinity != 0.0 for s in p.scores)


class TestQuestionRendering:
    def test_renders_ordered_questions_with_reasons(self):
        from kotowake.dialogue.questions import (
            render_prioritised_missing_premise_questions,
        )

        text = render_prioritised_missing_premise_questions(plan(TWO_CONDITIONS))
        assert "最も効く問いから順に" in text
        assert "理由:" in text
        assert "承認済" in text

    def test_empty_plan_renders_nothing(self):
        from kotowake.dialogue.questions import (
            render_prioritised_missing_premise_questions,
        )

        determined = """
        事実 F1: 出荷可(対象=品) = 真
        質問 Q1: 出荷可(対象=品) = ?
        """
        assert render_prioritised_missing_premise_questions(plan(determined)) == ""

    def test_decisive_first_is_called_out(self):
        from kotowake.dialogue.questions import (
            render_prioritised_missing_premise_questions,
        )

        p = plan(DECISIVE)
        text = render_prioritised_missing_premise_questions(p)
        if p.first is not None and p.first.decisive:
            assert "真偽どちらでも結論が定まる" in text
