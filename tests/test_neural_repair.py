"""NN の修復案が規則層を押しのけないことを固定する（N4）。

CLAUDE.md §2.1「NN は入出力インターフェースであって推論者ではない」。
修復案は候補を**足す**だけであり、規則層の出力を置き換える権利を
既定では持たない。同点なら規則層が残らなければならない。
"""

from kotowake.models.repair import (
    DEFAULT_RULE_CONFIDENCE,
    RepairProposal,
    apply_repairs,
    build_candidates,
    predicates_in,
)
from kotowake.v2.ranker import Candidate, CandidateSet, rank_candidate_set

RULE_JIR = "事実 F1: 通す(主体=前田, 対象=安全管理表) = 真"
GOLD_LIKE = "事実 F1: 確認する(主体=前田, 対象=安全管理表) = 真"


class TestPredicateExtraction:
    def test_variables_are_not_predicates(self):
        jir = "規則 R1: もし 会員(主体=?X) = 真 ならば 割引(主体=?X) = 真"
        assert predicates_in(jir) == ["会員", "割引"]

    def test_duplicates_collapse_in_order(self):
        jir = "事実 F1: 確認する(主体=A) = 真\n質問 Q1: 確認する(主体=A) = ?"
        assert predicates_in(jir) == ["確認する"]


class TestApplyRepairs:
    def test_only_the_predicate_changes(self):
        out = apply_repairs(RULE_JIR, [RepairProposal("通す", "確認する", 0.9)])
        assert out == GOLD_LIKE

    def test_roles_and_truth_values_are_untouched(self):
        # 述語だけを書き換える。役割も真理値も NN に触らせない。
        out = apply_repairs(RULE_JIR, [RepairProposal("通す", "確認する", 0.9)])
        assert "主体=前田" in out and "対象=安全管理表" in out and "= 真" in out

    def test_a_no_op_proposal_changes_nothing(self):
        out = apply_repairs(RULE_JIR, [RepairProposal("通す", "通す", 0.9)])
        assert out == RULE_JIR

    def test_a_predicate_is_not_matched_inside_another(self):
        jir = "事実 F1: 再確認する(主体=A) = 真\n事実 F2: 確認する(主体=B) = 真"
        out = apply_repairs(jir, [RepairProposal("確認する", "点検する", 0.9)])
        assert "再確認する(主体=A)" in out
        assert "点検する(主体=B)" in out


class TestCandidateOrder:
    def test_the_rule_layer_always_comes_first(self):
        built = build_candidates(RULE_JIR, [RepairProposal("通す", "確認する", 0.95)])
        assert built[0][0] == "rule"
        assert built[0][1] == RULE_JIR

    def test_no_repair_means_no_extra_candidate(self):
        built = build_candidates(RULE_JIR, [RepairProposal("通す", "通す", 0.95)])
        assert len(built) == 1

    def test_the_weakest_repair_sets_the_confidence(self):
        # 一つでも自信の無い書き換えが混ざれば、その案全体を信用しない。
        jir = "事実 F1: 通す(主体=A) = 真\n事実 F2: 出す(主体=B) = 真"
        built = build_candidates(
            jir,
            [RepairProposal("通す", "確認する", 0.99), RepairProposal("出す", "提出する", 0.31)],
        )
        assert built[1][2] == 0.31


class TestRuleLayerWinsTies:
    def _rank(self, candidates):
        return rank_candidate_set(
            CandidateSet(
                example_id="t",
                input="前田は安全管理表に目を通した。",
                candidates=tuple(
                    Candidate(candidate_id=cid, jir=jir, model_score=score)
                    for cid, jir, score in candidates
                ),
                expected_jir="",  # 推論時に gold は無い
            )
        )

    def test_equal_confidence_keeps_the_rule_layer(self):
        built = build_candidates(
            RULE_JIR,
            [RepairProposal("通す", "確認する", DEFAULT_RULE_CONFIDENCE)],
            rule_confidence=DEFAULT_RULE_CONFIDENCE,
        )
        assert self._rank(built).best.candidate_id == "rule"

    def test_a_less_confident_repair_loses(self):
        built = build_candidates(
            RULE_JIR,
            [RepairProposal("通す", "確認する", 0.20)],
            rule_confidence=0.9,
        )
        assert self._rank(built).best.candidate_id == "rule"

    def test_a_more_confident_repair_wins(self):
        built = build_candidates(
            RULE_JIR,
            [RepairProposal("通す", "確認する", 0.99)],
            rule_confidence=0.5,
        )
        assert self._rank(built).best.candidate_id == "rule+repair"

    def test_a_repair_that_breaks_the_jir_loses_however_confident(self):
        # 確信度がいくら高くても、parse/valid/grounded が落ちれば負ける。
        # これが CLAUDE.md §2.6 の検証可能性ループである。
        built = [
            ("rule", RULE_JIR, 0.5),
            ("rule+repair", "事実 F1: (((壊れた", 1.0),
        ]
        assert self._rank(built).best.candidate_id == "rule"
