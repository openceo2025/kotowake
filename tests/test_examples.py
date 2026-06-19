"""AGENTS.md §17 のテストケース（回帰の番人）。

M1 では JIR レベルで検証する。M2 で規則ベース 自然文→JIR が入ったら、
同じケースを自然文入力で検証するテストをここに追加する（このファイルは消さない）。
"""

import pytest

from kotowake.dialogue.manager import DialogueManager
from kotowake.jir.parser import parse_document
from kotowake.logic.atoms import Atom
from kotowake.logic.truth_values import TruthValue as TV

渡す_太郎花子本 = Atom.make("渡す", {"主体": "太郎", "相手": "花子", "対象": "本"})


def require_nlp():
    pytest.importorskip("fugashi")


class TestCase1SimpleFact:
    # 自然文: 太郎が花子に本を渡した。
    def test_jir(self):
        doc = parse_document("事実 F1: 渡す(主体=太郎, 相手=花子, 対象=本)")
        assert doc.facts[0].atom == 渡す_太郎花子本
        assert doc.facts[0].value is TV.TRUE

    def test_natural_language(self):
        require_nlp()
        response = DialogueManager().process("太郎が花子に本を渡した。")
        assert "事実1件" in response


class TestCase2WordOrderVariation:
    # 自然文: 本を花子に渡したのは太郎だ。 → Case 1 と同一の JIR に正規化される
    def test_same_atom_regardless_of_arg_order(self):
        doc = parse_document("事実 F1: 渡す(対象=本, 相手=花子, 主体=太郎)")
        assert doc.facts[0].atom == 渡す_太郎花子本

    def test_natural_language(self):
        require_nlp()
        dm = DialogueManager()
        dm.process("本を花子に渡したのは太郎だ。")
        response = dm.process("質問 Q1: 渡す(主体=太郎, 相手=花子, 対象=本) = ?")
        assert "= 真" in response


class TestCase3Negation:
    # 自然文: 太郎が花子に本を渡したわけではない。
    def test_negation_is_false(self):
        doc = parse_document("事実 F1: 渡す(主体=太郎, 相手=花子, 対象=本) = 偽")
        assert doc.facts[0].value is TV.FALSE

    def test_natural_language(self):
        require_nlp()
        dm = DialogueManager()
        dm.process("太郎が花子に本を渡したわけではない。")
        response = dm.process("質問 Q1: 渡す(主体=太郎, 相手=花子, 対象=本) = ?")
        assert "= 偽" in response


class TestCase4NotNecessarily:
    # 自然文: 太郎が花子に本を渡したとは限らない。 → 偽ではなく不明
    def test_not_necessarily_is_unknown_not_false(self):
        doc = parse_document("事実 P1: 渡す(主体=太郎, 相手=花子, 対象=本) = 不明")
        assert doc.facts[0].value is TV.UNKNOWN
        assert doc.facts[0].value is not TV.FALSE

    def test_natural_language(self):
        require_nlp()
        dm = DialogueManager()
        dm.process("太郎が花子に本を渡したとは限らない。")
        response = dm.process("質問 Q1: 渡す(主体=太郎, 相手=花子, 対象=本) = ?")
        assert "不明" in response
        # 最重要: 偽 ではないこと
        assert "= 偽" not in response


class TestCase5RuleAndException:
    # 自然文: 仕様変更がなければ納期短縮は可能。ただし部品納入が遅れた場合は不可能。
    #         今回は仕様変更はないが、部品納入は遅れている。じゃあ今回は可能？
    JIR = """
    規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真
    例外 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽
    事実 F1: 仕様変更() = 偽
    事実 F2: 遅延(対象=部品納入) = 真
    質問 Q1: 納期短縮(可能) = ?
    """

    def test_end_to_end(self):
        response = DialogueManager().process(self.JIR)
        # 最終結論: 例外規則が通常規則に優先し、納期短縮は不可能
        assert "納期短縮(可能) = 偽" in response
        # 証明列が返ること: 両規則の発火と、例外の優先による解決が見えること
        assert "根拠:" in response
        assert "規則 R1 発火" in response
        assert "例外 R2 発火" in response
        assert "例外規則の優先" in response

    def test_engine_level(self):
        doc = parse_document(self.JIR)
        facts, rules, priorities = doc.to_logic()
        from kotowake.logic.engine import infer

        result = infer(facts, rules, priorities)
        assert result.value_of(Atom.make("納期短縮", modality="可能")) is TV.FALSE


class TestPresumptionExample:
    # examples/jir_samples.md: 推定の伝播
    def test_kamoshirenai_propagates_as_presumed(self):
        response = DialogueManager().process(
            """
            規則 R1: もし 雨が降る()=真 ならば 中止(対象=試合)=真
            事実 F1: 雨が降る() = 推定真
            質問 Q1: 中止(対象=試合) = ?
            """
        )
        assert "中止(対象=試合) = 推定真" in response
