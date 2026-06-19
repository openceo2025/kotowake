import pytest

from kotowake.dialogue.manager import DialogueManager
from kotowake.dialogue.questions import (
    render_hole_questions,
    render_missing_premise_questions,
)
from kotowake.logic.atoms import Atom
from kotowake.logic.engine import MissingPremise
from kotowake.nlp.holes import HoleProposal


def test_hole_question_mentions_role_and_statement():
    text = render_hole_questions(
        [
            HoleProposal(
                "H1",
                "F1",
                "確認する",
                "主体",
                "確認する は通常 主体 を要求するが、自然文では省略されている可能性がある",
            )
        ]
    )

    assert "省略された項" in text
    assert "確認する の 主体 は何か？" in text
    assert "対象文: F1" in text


def test_missing_premise_question_mentions_rule_condition():
    text = render_missing_premise_questions(
        [
            MissingPremise(
                Atom.make("仕様変更", {}),
                "R1",
            )
        ]
    )

    assert "未確定情報は1つ" in text
    assert "仕様変更() の真偽が不明（R1 の条件）" in text
    assert "仕様変更() は成り立つか？" in text


def test_natural_input_with_hole_returns_question_without_registration():
    pytest.importorskip("fugashi")
    manager = DialogueManager()

    response = manager.process_natural("資料を確認した。")

    assert "省略された項" in response
    assert "確認する の 主体 は何か？" in response
    assert manager.state.facts == []


def test_contradiction_stays_pending_until_priority_clarifies():
    manager = DialogueManager()

    first = manager.process(
        """
        規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真
        規則 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽
        事実 F1: 仕様変更() = 偽
        事実 F2: 遅延(対象=部品納入) = 真
        質問 Q1: 納期短縮(可能) = ?
        """
    )

    assert "納期短縮(可能) = 矛盾" in first
    assert "確認が必要" in first
    assert "競合している主張" in first
    assert "優先: R2 > R1" in first
    assert len(manager.state.pending_queries) == 1

    clarified = manager.process("優先: R2 > R1")

    assert "納期短縮(可能) = 偽" in clarified
    assert manager.state.pending_queries == []
