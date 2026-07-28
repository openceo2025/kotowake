"""gold が要求する発話行為の保存を固定する。

gold に 質問 行があるなら本文は問うていなければならず、
事実 行があるなら本文は述べていなければならない。
片方が落ちたパラフレーズに元の gold を付けると、
「問うていない文から質問を作れ」と教えることになる。

この欠陥は族を実際に読んで見つけた。読んで見つけたものを機械化するのが
順序であり、機械化したものを再び読む必要はない。
"""

from kotowake.v2.corpus.gates import run_mechanical_checks

FACT_AND_QUESTION = (
    "事実 F1: 確認する(主体=原田, 対象=品質記録) = 真\n"
    "質問 Q1: 確認する(主体=原田, 対象=品質記録) = ?"
)
QUESTION_ONLY = "質問 Q1: 確認する(主体=原田, 対象=品質記録) = ?"


class TestBothActsRequired:
    def test_both_present_passes(self):
        checks = run_mechanical_checks(
            "品質記録について原田の確認が取れた。原田は品質記録を確認したか？",
            "原田が品質記録をチェックした。原田は品質記録を確認したのか？",
            FACT_AND_QUESTION,
        )
        assert checks.speech_acts_preserved
        assert checks.ok

    def test_question_lost_is_rejected(self):
        checks = run_mechanical_checks(
            "品質記録について原田の確認が取れた。原田は品質記録を確認したか？",
            "品質記録につきまして、原田の方で確認が取れております。",
            FACT_AND_QUESTION,
        )
        assert not checks.speech_acts_preserved
        assert "question_lost" in checks.failures

    def test_assertion_lost_is_rejected(self):
        checks = run_mechanical_checks(
            "品質記録について原田の確認が取れた。原田は品質記録を確認したか？",
            "原田は品質記録を確認されましたでしょうか。",
            FACT_AND_QUESTION,
        )
        assert not checks.speech_acts_preserved
        assert "assertion_lost" in checks.failures

    def test_indirect_speech_is_not_a_question(self):
        # 「〜かと問う」は問いの報告であって問いではない。
        checks = run_mechanical_checks(
            "品質記録について原田の確認が取れた。原田は品質記録を確認したか？",
            "記録は原田が作成した。それなのに、原田が作成したかと確認する。",
            FACT_AND_QUESTION,
        )
        assert not checks.speech_acts_preserved


class TestClauseJoiningIsNotMisread:
    """主張と問いが一文に同居している場合を誤検出しない。"""

    def test_kedo_joins_assertion_and_question(self):
        checks = run_mechanical_checks(
            "品質記録について原田の確認が取れた。原田は品質記録を確認したか？",
            "品質記録、原田の確認は取れたけど、原田はちゃんと確認したの？",
            FACT_AND_QUESTION,
        )
        assert checks.speech_acts_preserved

    def test_ga_joins_assertion_and_question(self):
        checks = run_mechanical_checks(
            "品質記録について原田の確認が取れた。原田は品質記録を確認したか？",
            "原田さんは品質記録に目を通されましたが、ご確認はなさいましたでしょうか？",
            FACT_AND_QUESTION,
        )
        assert checks.speech_acts_preserved


class TestOnlyWhatGoldDemands:
    def test_question_only_gold_does_not_require_an_assertion(self):
        checks = run_mechanical_checks(
            "原田は品質記録を確認したか？",
            "原田は品質記録を確認したのですか？",
            QUESTION_ONLY,
        )
        assert checks.speech_acts_preserved

    def test_check_is_skipped_without_gold(self):
        checks = run_mechanical_checks("原田は確認したか？", "原田は確認しました。")
        assert checks.speech_acts_preserved
        assert checks.ok
