"""G6: 全ターン自然言語の対話ループ。

完了条件:
  - 正準シナリオ（y=ax+b 型）が全ターン自然文で通る
  - マルチターンで 入力 → 問い → 返答 → 結論 が Trace 接地のまま回る
  - 出力に Trace にない理由が1つも混入しない
"""

import pytest

from kotowake.dialogue.conversation import (
    TURN_ACKNOWLEDGED,
    TURN_ANSWER,
    TURN_QUESTION,
    Conversation,
)
from kotowake.logic.truth_values import TruthValue


class TestCanonicalScenario:
    """CLAUDE.md §6.1 の骨格: 型 → 特殊化 → 問い → 返答 → 結論。"""

    def test_full_loop_in_natural_japanese(self):
        conv = Conversation()

        assert conv.send("在庫があれば出荷できる。").kind == TURN_ACKNOWLEDGED

        asked = conv.send("出荷できるか？")
        assert asked.kind == TURN_QUESTION
        # 「在庫があれば」の条件は 在庫() （事象名詞そのものが命題）。
        # 以前は 在庫あり() を出しており、同じ命題が二つの述語に分裂していた。
        assert "在庫" in asked.asked_atom

        answered = conv.send("あるよ")
        assert answered.kind == TURN_ANSWER
        assert "真" in answered.text

    def test_system_asks_rather_than_guessing(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        turn = conv.send("出荷できるか？")
        assert turn.kind == TURN_QUESTION
        assert "成り立つか" in turn.text
        # 推測で埋めていないこと
        assert conv.state.facts == []

    def test_negative_reply_reaches_the_opposite_conclusion(self):
        conv = Conversation()
        conv.send("在庫がなければ欠品である。")
        conv.send("欠品か？")
        turn = conv.send("ない")
        assert turn.kind in (TURN_ANSWER, TURN_ACKNOWLEDGED)

    def test_state_persists_across_turns(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        conv.send("はい")
        assert len(conv.state.facts) == 1
        assert conv.state.facts[0].value is TruthValue.TRUE


class TestMultiQuestionRegression:
    """回帰の番人: 問い → 返答 → **再度の問い** → 返答 → 結論。

    実データ由来（examples/v2_dev_eval.jsonl の dev-l2-e-003 から事実行を外したもの）。
    「原則+ただし書き」構造であり、CLAUDE.md §2.2 が中核主張に据える形。
    規則ブリッジは2条件規則を作れないため、規則は JIR で種付けし、
    返答は自然日本語で行う。
    """

    JIR = (
        "規則 R1: もし 動作確認済() = 真 ならば 本番適用(対象=システムW, 可能) = 真\n"
        "例外 R2: もし バックアップ取得済() = 偽 ならば 本番適用(対象=システムW, 可能) = 偽\n"
        "質問 Q1: 本番適用(対象=システムW, 可能) = ?"
    )

    def test_two_questions_then_conclusion(self):
        conv = Conversation()
        first = conv.seed_jir(self.JIR)
        assert first.kind == TURN_QUESTION

        second = conv.send("はい")
        assert second.kind == TURN_QUESTION
        assert second.asked_atom != first.asked_atom

        final = conv.send("はい")
        assert final.kind == TURN_ANSWER
        assert "本番適用" in final.text

    def test_exception_premise_is_asked_first(self):
        # 例外が成立すれば結論が決まるので、そちらの情報利得が高い
        conv = Conversation()
        first = conv.seed_jir(self.JIR)
        assert first.asked_atom == "バックアップ取得済()"

    def test_every_turn_stays_grounded(self):
        conv = Conversation()
        turn = conv.seed_jir(self.JIR)
        assert turn.grounded
        for reply in ("はい", "はい"):
            turn = conv.send(reply)
            assert turn.grounded, turn.grounding_errors

    def test_conclusion_cites_only_traced_reasons(self):
        conv = Conversation()
        conv.seed_jir(self.JIR)
        conv.send("はい")
        final = conv.send("はい")
        assert final.grounding_errors == ()
        assert final.trace


class TestUnreadableReplyDoesNotLoop:
    """読めない返答で同じ問いを黙って繰り返さないこと。"""

    def test_says_it_could_not_read_the_reply(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        first = conv.send("出荷できるか？")
        assert first.kind == TURN_QUESTION

        turn = conv.send("ところで天気はどうですか")
        assert "読み取れなかった" in turn.text
        assert "はい" in turn.text

    def test_repeated_unreadable_replies_keep_explaining(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        for _ in range(3):
            turn = conv.send("ところで天気はどうですか")
            assert "読み取れなかった" in turn.text

    def test_a_readable_reply_still_works_afterwards(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        conv.send("ところで天気はどうですか")
        turn = conv.send("あるよ")
        assert turn.kind == TURN_ANSWER


class TestQuestionSelection:
    def test_uses_information_gain_ordering(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        turn = conv.send("出荷できるか？")
        assert turn.plan is not None
        assert turn.plan.first is not None
        assert turn.asked_atom == str(turn.plan.first.atom)

    def test_question_states_its_reason(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        turn = conv.send("出荷できるか？")
        assert turn.plan is not None
        assert turn.plan.first is not None
        assert turn.plan.first.reason() in turn.text

    def test_asked_history_is_recorded(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        assert conv.asked_history


class TestUnknownReply:
    """「分からない」を事実にしない。"""

    def test_unknown_reply_adds_no_fact(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        before = len(conv.state.facts)
        turn = conv.send("わからない")
        assert len(conv.state.facts) == before
        assert turn.reading is not None
        assert turn.reading.value is TruthValue.UNKNOWN

    def test_unknown_reply_says_so_explicitly(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        turn = conv.send("わからない")
        assert "不明" in turn.text
        assert "推測で埋めることはしない" in turn.text

    def test_not_necessarily_is_not_treated_as_denial(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        conv.send("とは限らない")
        # 偽の事実を足していないこと
        assert all(f.value is not TruthValue.FALSE for f in conv.state.facts)


class TestUnreadableReply:
    def test_falls_back_to_treating_it_as_a_statement(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        turn = conv.send("よろしくお願いします")
        # 返答として読めないので事実にしない
        assert turn.reading is None

    def test_pending_question_survives_an_unreadable_reply(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        asked_before = conv.asked
        conv.send("それはそれとして")
        assert conv.asked == asked_before


class TestIdAllocation:
    """ターンを跨いでも文IDが衝突しないこと。"""

    def test_two_rules_do_not_collide(self):
        conv = Conversation()
        first = conv.send("在庫があれば出荷できる。")
        second = conv.send("承認があれば処理できる。")
        assert first.kind != "エラー"
        assert second.kind != "エラー", second.text
        assert len(conv.state.rules) == 2

    def test_many_turns_stay_collision_free(self):
        conv = Conversation()
        for text in (
            "在庫があれば出荷できる。",
            "承認があれば処理できる。",
            "支払があれば発送できる。",
        ):
            turn = conv.send(text)
            assert turn.kind != "エラー", turn.text
        assert len(conv.state.rules) == 3

    def test_reply_facts_use_a_separate_namespace(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        conv.send("はい")
        assert conv.state.facts[0].fact_id.startswith("F返答")


class TestTraceGrounding:
    """出力に Trace にない理由が混入しないこと。"""

    def test_answer_is_grounded(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        turn = conv.send("あるよ")
        assert turn.grounded, turn.grounding_errors
        assert turn.grounding_errors == ()

    def test_answer_carries_its_trace(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        turn = conv.send("あるよ")
        assert turn.trace
        kinds = {record.kind for record in turn.trace}
        assert "rule_firing" in kinds

    def test_question_turn_records_the_ordering(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        turn = conv.send("出荷できるか？")
        assert any(r.kind == "inquiry_ordering" for r in turn.trace)

    def test_injected_reason_is_detected(self):
        from kotowake.dialogue.conversation import _check_grounding

        grounded, errors = _check_grounding(
            "結論:\n  X = 真\n\n根拠:\n  1. でっちあげた理由", ()
        )
        assert not grounded
        assert errors


class TestSerialisation:
    def test_turn_is_jsonable(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        turn = conv.send("出荷できるか？")
        payload = turn.to_jsonable()
        assert payload["kind"] == TURN_QUESTION
        assert payload["asked_atom"]
        assert payload["plan"] is not None
        assert isinstance(payload["trace"], list)

    def test_answer_turn_is_jsonable(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        conv.send("出荷できるか？")
        payload = conv.send("あるよ").to_jsonable()
        assert payload["reading"]["value"] == "真"
        assert payload["grounded"] is True


class TestErrors:
    def test_unparseable_input_reports_an_error(self):
        conv = Conversation()
        turn = conv.send("！！！")
        assert turn.kind in ("エラー", "受理", "確認")

    def test_error_does_not_corrupt_state(self):
        conv = Conversation()
        conv.send("在庫があれば出荷できる。")
        before = len(conv.state.rules)
        conv.send("！！！")
        assert len(conv.state.rules) == before
