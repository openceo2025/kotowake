"""P4-100 の比較基盤を固定する。

**モデルより先にここを固める。** A と B に同じ候補・同じ手続きを
与えられなければ、出た差がモデルの差か条件の差か分からない。
"""

import pytest

from kotowake.v2.p4_100 import (
    RuleOnlyScorer,
    evaluate_arm,
    generate_candidates,
)
from kotowake.v2.p4_100.candidates import CandidateSet
from kotowake.v2.p4_100.scorers import OracleScorer

GOLD = "事実 F1: 確認する(主体=前田, 対象=安全管理表) = 真"
RULE = "事実 F1: 通す(主体=前田, 対象=安全管理表) = 真"
LEXICON = ("確認する", "提出する", "作成する")
SENTENCE = "前田は安全管理表に目を通した。"


def build(rule_jir=RULE, lexicon=LEXICON):
    return generate_candidates("t1", SENTENCE, rule_jir, lexicon)


class TestCandidateGeneration:
    def test_the_rule_output_is_always_first(self):
        assert build().candidates[0].origin == "rule"
        assert build().candidates[0].jir == RULE

    def test_it_is_deterministic(self):
        assert build().jirs == build().jirs

    def test_only_predicates_are_rewritten(self):
        # 役割・真理値・構造には触らない。NN に否定や条件を決めさせない。
        for candidate in build().candidates:
            assert "主体=前田" in candidate.jir
            assert "対象=安全管理表" in candidate.jir
            assert candidate.jir.endswith("= 真")

    def test_each_rewrite_changes_exactly_one_predicate(self):
        for candidate in build().candidates[1:]:
            assert len(candidate.replaced) == 1

    def test_the_budget_is_respected(self):
        big = tuple(f"述語{i}" for i in range(200))
        assert len(generate_candidates("t", SENTENCE, RULE, big, max_candidates=8).candidates) <= 8

    def test_an_empty_rule_output_still_yields_one_candidate(self):
        out = generate_candidates("t", SENTENCE, "", LEXICON)
        assert len(out.candidates) == 1


class TestOracleAtK:
    """gold が top-k に居るかどうかで、候補生成と ranker を切り分ける。"""

    ROWS = [{"target_jir": GOLD}]

    def test_oracle_reaches_gold_when_the_pool_contains_it(self):
        sets = [build()]
        metrics = evaluate_arm(
            "oracle", self.ROWS, sets, OracleScorer(GOLD), k_values=(1, 10)
        )
        assert metrics.oracle_at[10] == 1.0

    def test_oracle_cannot_reach_gold_when_the_pool_lacks_it(self):
        # 語彙に正解が無ければ、どの ranker でも届かない = 候補生成の問題
        sets = [build(lexicon=("提出する", "作成する"))]
        metrics = evaluate_arm(
            "oracle", self.ROWS, sets, OracleScorer(GOLD), k_values=(1, 10)
        )
        assert metrics.oracle_at[10] == 0.0

    def test_rule_only_misses_what_oracle_finds(self):
        # 同じ候補集合で、選び方だけが違う = ranker の問題
        sets = [build()]
        rule = evaluate_arm("rule", self.ROWS, sets, RuleOnlyScorer(), k_values=(1,))
        oracle = evaluate_arm(
            "oracle", self.ROWS, sets, OracleScorer(GOLD), k_values=(1,)
        )
        assert rule.top1_content_match == 0.0
        assert oracle.top1_content_match == 1.0


class TestRuleOnlyBaseline:
    def test_it_selects_the_rule_output(self):
        rows = [{"target_jir": GOLD}]
        metrics = evaluate_arm("rule", rows, [build()], RuleOnlyScorer())
        assert metrics.baseline_content_match == metrics.top1_content_match
        assert metrics.fixed == 0 and metrics.broke == 0

    def test_it_never_breaks_a_correct_rule_output(self):
        rows = [{"target_jir": RULE}]  # 規則層が既に正解
        metrics = evaluate_arm("rule", rows, [build()], RuleOnlyScorer())
        assert metrics.broke == 0
        assert metrics.top1_content_match == 1.0


class TestRequiredMetricsArePresent:
    """AGENTS.md §19.6 の必須指標が欠けていないこと。"""

    def test_every_required_field_is_reported(self):
        rows = [{"target_jir": GOLD}]
        metrics = evaluate_arm("rule", rows, [build()], RuleOnlyScorer()).to_dict()
        for field in (
            "top1_content_match",
            "top1_logic_result_match",
            "predicate_accuracy",
            "role_f1",
            "truth_value_accuracy",
            "hole_rate",
            "parse_rate",
            "validate_rate",
            "grounding_rate",
            "oracle_at",
            "fixed",
            "broke",
            "seconds",
            "peak_vram_mb",
        ):
            assert field in metrics, f"{field} が報告されていない"


class TestScorerContract:
    def test_a_wrong_length_score_is_rejected(self):
        class Broken:
            name = "broken"

            def score(self, sentence, candidates):
                return [1.0]

        rows = [{"target_jir": GOLD}]
        with pytest.raises(ValueError, match="候補数"):
            evaluate_arm("broken", rows, [build()], Broken())

    def test_invalid_candidates_are_not_selected(self):
        # 論理層が最終権威。点数がいくら高くても壊れた JIR は採らない。
        broken = CandidateSet(
            example_id="t",
            sentence=SENTENCE,
            rule_jir=RULE,
            candidates=build().candidates
            + (type(build().candidates[0])(jir="事実 F1: (((", origin="rewrite"),),
        )

        class PrefersLast:
            name = "prefers-last"

            def score(self, sentence, candidates):
                return [float(i) for i in range(len(candidates))]

        rows = [{"target_jir": GOLD}]
        metrics = evaluate_arm("x", rows, [broken], PrefersLast(), require_valid=True)
        assert metrics.parse_rate == 1.0
