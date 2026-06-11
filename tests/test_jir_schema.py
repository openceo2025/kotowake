"""アトムと JIR スキーマの基本性質。"""

import pytest

from kotowake.jir.schema import FactStatement, JirDocument, RuleStatement
from kotowake.logic.atoms import Atom
from kotowake.logic.engine import Condition
from kotowake.logic.truth_values import TruthValue as TV


class TestAtom:
    def test_arg_order_is_canonical(self):
        # 語順・記述順の違いが同一アトムに潰れる（スクランブリング不変性）
        a = Atom.make("渡す", {"主体": "太郎", "相手": "花子", "対象": "本"})
        b = Atom.make("渡す", {"対象": "本", "主体": "太郎", "相手": "花子"})
        assert a == b
        assert hash(a) == hash(b)

    def test_modality_is_part_of_identity(self):
        assert Atom.make("納期短縮", modality="可能") != Atom.make("納期短縮", modality="義務")
        assert Atom.make("納期短縮", modality="可能") != Atom.make("納期短縮")

    def test_unknown_modality_rejected(self):
        with pytest.raises(ValueError):
            Atom.make("納期短縮", modality="希望")

    def test_str(self):
        a = Atom.make("渡す", {"主体": "太郎", "対象": "本"})
        assert str(a) == "渡す(主体=太郎, 対象=本)"
        assert str(Atom.make("納期短縮", modality="可能")) == "納期短縮(可能)"

    def test_role_access(self):
        a = Atom.make("渡す", {"主体": "太郎"})
        assert a.role("主体") == "太郎"
        assert a.role("対象") is None


class TestDocument:
    def test_to_logic(self):
        atom = Atom.make("仕様変更")
        goal = Atom.make("納期短縮", modality="可能")
        doc = JirDocument(
            facts=(FactStatement("F1", atom, TV.FALSE),),
            rules=(
                RuleStatement(
                    "R1", "規則", (Condition(atom, TV.FALSE),), goal, TV.TRUE
                ),
            ),
        )
        facts, rules, priorities = doc.to_logic()
        assert facts[0].atom == atom and facts[0].value is TV.FALSE
        assert rules[0].conclusion == goal
        assert priorities == frozenset()
        assert doc.statement_ids == ("F1", "R1")

    def test_render_roundtrips_through_parser(self):
        from kotowake.jir.parser import parse_document

        text = """
        規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真
        事実 F1: 仕様変更() = 偽
        質問 Q1: 納期短縮(可能) = ?
        """
        doc = parse_document(text)
        doc2 = parse_document(doc.render())
        # render→parse で論理内容（source_text 以外）が一致すること
        assert doc2.to_logic() == doc.to_logic()
        assert doc2.facts[0].atom == doc.facts[0].atom
        assert doc2.rules[0].conditions == doc.rules[0].conditions
        assert doc2.rules[0].conclusion == doc.rules[0].conclusion
        assert doc2.queries[0].atom == doc.queries[0].atom
