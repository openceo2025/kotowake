"""oracle@k が「候補生成の問題」と「ranker の問題」を分けることを固定する。

これは P4-100 の中心的な道具である。区別なしにモデルを触ると、
直っているのがどちらか分からない（AGENTS.md §19.6 の趣旨）。

calibration 上での実測では oracle@k が k によらず規則層の正解率と
一致し、**書き換え候補が一度も gold に届いていない**ことが分かった。
これは ranker をいくら良くしても動かない。
"""

from kotowake.v2.p4_100 import RuleOnlyScorer, evaluate_arm, generate_candidates
from kotowake.v2.p4_100.scorers import OracleScorer

GOLD = "事実 F1: 確認する(主体=前田, 対象=帳簿) = 真"
RULE_WRONG = "事実 F1: 通す(主体=前田, 対象=帳簿) = 真"
SENTENCE = "前田は帳簿に目を通した。"


class TestOracleSeparatesTheTwoFailures:
    def test_flat_oracle_means_the_pool_never_reaches_gold(self):
        """oracle@1 == oracle@k は候補生成の問題を示す。

        語彙に正解が無ければ、どの k でも到達率は変わらない。
        """
        rows = [{"target_jir": GOLD}]
        sets = [generate_candidates("t", SENTENCE, RULE_WRONG, ("提出する", "作成する"))]
        metrics = evaluate_arm(
            "oracle", rows, sets, OracleScorer(GOLD), k_values=(1, 5, 20)
        )
        assert metrics.oracle_at[1] == metrics.oracle_at[20] == 0.0

    def test_rising_oracle_means_the_ranker_is_the_problem(self):
        """oracle@k が k とともに上がるなら、候補は届いている。

        top1 で取れないのは順位づけの問題であり、候補生成ではない。
        """
        rows = [{"target_jir": GOLD}]
        sets = [
            generate_candidates(
                "t", SENTENCE, RULE_WRONG, ("提出する", "作成する", "確認する")
            )
        ]
        rule = evaluate_arm("rule", rows, sets, RuleOnlyScorer(), k_values=(1, 20))
        assert rule.oracle_at[1] == 0.0, "規則層は誤っている前提"
        assert rule.oracle_at[20] == 1.0, "候補には gold が入っている"

    def test_the_ceiling_is_reported_as_oracle_at_the_pool_size(self):
        rows = [{"target_jir": GOLD}]
        sets = [
            generate_candidates(
                "t", SENTENCE, RULE_WRONG, ("提出する", "確認する")
            )
        ]
        metrics = evaluate_arm(
            "oracle", rows, sets, OracleScorer(GOLD), k_values=(len(sets[0].candidates),)
        )
        assert metrics.oracle_at[len(sets[0].candidates)] == 1.0


class TestPredicateSubstitutionHasLimits:
    """書き換えは述語名しか直せない。役割や構造の差には届かない。

    calibration で規則層が落ちる主因は、述語名ではなく
    出力の構造そのものが違うことだった。候補生成の設計上の限界であり、
    ranker では回復できない。
    """

    def test_a_role_difference_is_unreachable(self):
        gold = "事実 F1: 確認する(主体=前田, 対象=帳簿) = 真"
        rule = "事実 F1: 確認する(主体=帳簿, 対象=前田) = 真"  # 役割が逆
        sets = [generate_candidates("t", SENTENCE, rule, ("確認する", "点検する"))]
        metrics = evaluate_arm(
            "oracle", [{"target_jir": gold}], sets, OracleScorer(gold), k_values=(50,)
        )
        assert metrics.oracle_at[50] == 0.0

    def test_a_line_count_difference_is_unreachable(self):
        gold = "事実 F1: 確認する(主体=前田) = 真\n質問 Q1: 確認する(主体=前田) = ?"
        rule = "事実 F1: 確認する(主体=前田) = 真"
        sets = [generate_candidates("t", SENTENCE, rule, ("確認する", "点検する"))]
        metrics = evaluate_arm(
            "oracle", [{"target_jir": gold}], sets, OracleScorer(gold), k_values=(50,)
        )
        assert metrics.oracle_at[50] == 0.0
