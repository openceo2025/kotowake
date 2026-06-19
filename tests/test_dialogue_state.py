"""対話状態のテスト: ターン横断の蓄積・不足前提駆動の対話・質問の再評価。"""

from kotowake.dialogue.manager import DialogueManager
from kotowake.dialogue.state import DialogueState
from kotowake.jir.parser import parse_document


class TestDialogueState:
    def test_accumulates_across_documents(self):
        state = DialogueState()
        state.add_document(parse_document("規則 R1: もし 雨が降る()=真 ならば 中止()=真"))
        state.add_document(parse_document("事実 F1: 雨が降る()"))
        assert len(state.rules) == 1
        assert len(state.facts) == 1
        assert state.known_ids == {"R1", "F1"}

    def test_update_document_replaces_fact_by_id(self):
        state = DialogueState()
        state.add_document(parse_document("事実 F1: 雨が降る() = 真"))
        state.update_document(parse_document("事実 F1: 雨が降る() = 偽"))

        assert len(state.facts) == 1
        assert str(state.facts[0].value) == "偽"


class TestDialogueManager:
    def test_acknowledgement_without_query(self):
        m = DialogueManager()
        response = m.process("事実 F1: 雨が降る()\n規則 R1: もし 雨が降る()=真 ならば 中止()=真")
        assert "事実1件" in response
        assert "規則1件" in response

    def test_missing_premise_dialogue(self):
        """AGENTS.md §11: 結論が出ないとき不足前提を質問として返し、
        後のターンで事実が足されたら保持していた質問に答える。"""
        m = DialogueManager()
        turn1 = m.process(
            """
            規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真
            例外 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽
            質問 Q1: 納期短縮(可能) = ?
            """
        )
        assert "未確定" in turn1
        assert "不足前提" in turn1
        assert "仕様変更()" in turn1
        assert "遅延(対象=部品納入)" in turn1
        assert len(m.state.pending_queries) == 1  # 未回答の質問は保持される

        turn2 = m.process("事実 F1: 仕様変更() = 偽\n事実 F2: 遅延(対象=部品納入) = 偽")
        assert "納期短縮(可能) = 真" in turn2
        assert m.state.pending_queries == []  # 回答済みの質問は解消される

    def test_parse_error_is_reported_with_line(self):
        m = DialogueManager()
        response = m.process("事実 F1: 雨が降る()\nワケノワカラナイ行")
        assert response.startswith("入力エラー:")
        assert "2行目" in response

    def test_duplicate_id_across_turns_is_rejected(self):
        m = DialogueManager()
        m.process("事実 F1: 雨が降る()")
        response = m.process("事実 F1: 風が吹く()")
        assert response.startswith("入力エラー:")
        assert len(m.state.facts) == 1  # 拒否された入力は状態を汚さない

    def test_priority_can_reference_rule_from_earlier_turn(self):
        m = DialogueManager()
        m.process(
            "規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真\n"
            "規則 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽"
        )
        response = m.process(
            "優先: R2 > R1\n"
            "事実 F1: 仕様変更() = 偽\n"
            "事実 F2: 遅延(対象=部品納入) = 真\n"
            "質問 Q1: 納期短縮(可能) = ?"
        )
        assert "納期短縮(可能) = 偽" in response

    def test_explicit_add_query_update_flow(self):
        m = DialogueManager()

        add_response = m.add("事実 F1: 雨が降る() = 真")
        query_response = m.query("質問 Q1: 雨が降る() = ?")
        update_response = m.update("事実 F1: 雨が降る() = 偽")
        second_query = m.query("質問 Q2: 雨が降る() = ?")

        assert "事実1件" in add_response
        assert "雨が降る() = 真" in query_response
        assert "登録: 事実1件" in update_response
        assert "雨が降る() = 偽" in second_query

    def test_unsupported_natural_sentence_returns_input_error(self):
        m = DialogueManager()
        response = m.process(
            "仕様変更がなければ納期短縮は可能。"
            "ただし部品納入が遅れた場合は不可能。"
            "じゃあ今回は可能？"
        )
        assert response.startswith("入力エラー:")
        assert "自然文をJIRへ変換できません" in response
