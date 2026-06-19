"""M2: 規則ベース NLP 自然文→JIR 変換のテスト。

AGENTS.md §17 Case 1-4 を自然文入力で検証する。
"""

import pytest

pytest.importorskip("fugashi")

from kotowake.dialogue.manager import DialogueManager
from kotowake.jir.parser import parse_document
from kotowake.logic.atoms import Atom
from kotowake.logic.truth_values import TruthValue as TV
from kotowake.nlp.converter import natural_to_jir

渡す_太郎花子本 = Atom.make("渡す", {"主体": "太郎", "相手": "花子", "対象": "本"})
渡す_norm = "渡す(主体=太郎, 対象=本, 相手=花子)"


class TestCase1SimpleFact:
    """Case 1: 太郎が花子に本を渡した。→ 単純事実"""

    def test_converts_to_fact(self):
        jir = natural_to_jir("太郎が花子に本を渡した。")
        doc = parse_document(jir)
        assert len(doc.facts) == 1
        assert doc.facts[0].atom == 渡す_太郎花子本
        assert doc.facts[0].value is TV.TRUE

    def test_e2e_through_manager(self):
        dm = DialogueManager()
        response = dm.process("太郎が花子に本を渡した。")
        # 登録応答が返ること
        assert "事実1件" in response


class TestCase2CleftNormalization:
    """Case 2: 本を花子に渡したのは太郎だ。→ 分裂文から Case 1 と同一アトム"""

    def test_cleft_to_same_atom(self):
        jir = natural_to_jir("本を花子に渡したのは太郎だ。")
        doc = parse_document(jir)
        assert doc.facts[0].atom == 渡す_太郎花子本

    def test_e2e_through_manager(self):
        dm = DialogueManager()
        dm.process("本を花子に渡したのは太郎だ。")
        # 同じアトムが登録されたか、クエリで確認
        response = dm.process("質問 Q1: 渡す(主体=太郎, 相手=花子, 対象=本) = ?")
        assert "渡す(主体=太郎, 対象=本, 相手=花子) = 真" in response


class TestCase3Negation:
    """Case 3: わけではない → 偽"""

    def test_wakedenai_is_false(self):
        jir = natural_to_jir("太郎が花子に本を渡したわけではない。")
        doc = parse_document(jir)
        assert doc.facts[0].atom == 渡す_太郎花子本
        assert doc.facts[0].value is TV.FALSE

    def test_e2e_through_manager(self):
        dm = DialogueManager()
        dm.process("太郎が花子に本を渡したわけではない。")
        response = dm.process("質問 Q1: 渡す(主体=太郎, 相手=花子, 対象=本) = ?")
        assert "= 偽" in response


class TestCase4NotNecessarily:
    """Case 4: とは限らない → 不明（偽ではない！）"""

    def test_tohakagiranai_is_unknown(self):
        jir = natural_to_jir("太郎が花子に本を渡したとは限らない。")
        doc = parse_document(jir)
        assert doc.facts[0].atom == 渡す_太郎花子本
        assert doc.facts[0].value is TV.UNKNOWN
        assert doc.facts[0].value is not TV.FALSE

    def test_e2e_through_manager(self):
        dm = DialogueManager()
        dm.process("太郎が花子に本を渡したとは限らない。")
        response = dm.process("質問 Q1: 渡す(主体=太郎, 相手=花子, 対象=本) = ?")
        assert "不明" in response
        # 最重要: 偽 ではないこと
        assert "= 偽" not in response


class TestPresumedTrue:
    """かもしれない → 推定真"""

    def test_kamoshirenai_is_presumed_true(self):
        jir = natural_to_jir("太郎が花子に本を渡したかもしれない。")
        doc = parse_document(jir)
        assert doc.facts[0].atom == 渡す_太郎花子本
        assert doc.facts[0].value is TV.PRESUMED_TRUE


class TestMultiSentence:
    """複数文の処理"""

    def test_two_sentences_produce_two_facts(self):
        jir = natural_to_jir("太郎が花子に本を渡した。花子が本を受け取った。")
        doc = parse_document(jir)
        assert len(doc.facts) == 2
        assert doc.facts[0].stmt_id == "F1"
        assert doc.facts[1].stmt_id == "F2"


class TestEmptyInput:
    """空入力"""

    def test_empty_text_returns_empty(self):
        assert natural_to_jir("") == ""

    def test_whitespace_returns_empty(self):
        assert natural_to_jir("   ") == ""


class TestUnknownSuffix:
    """未知の文末様相でも述語項構造は正しく抽出されること"""

    def test_unknown_modality_still_extracts_correct_atom(self):
        # 「ようだ」の様相部分は未知だが、述語・引数は正しく抽出される
        jir = natural_to_jir("太郎が花子に本を渡したようだ。")
        doc = parse_document(jir)
        assert doc.facts[0].atom == 渡す_太郎花子本
        assert doc.facts[0].value is TV.TRUE  # デフォルトで真


class TestCoreParticleExpansion:
    """V2-330: core particles and topic extraction."""

    def test_topic_ha_supplies_subject_when_ga_is_absent(self):
        jir = natural_to_jir("太郎は会議室で資料を確認した。")
        doc = parse_document(jir)

        assert doc.facts[0].atom == Atom.make(
            "確認する",
            {"主体": "太郎", "場所": "会議室", "対象": "資料"},
        )

    def test_origin_direction_and_limit_particles(self):
        jir = natural_to_jir("太郎が大阪から東京へ資料を送った。資料を明日まで保管した。")
        doc = parse_document(jir)

        assert doc.facts[0].atom == Atom.make(
            "送る",
            {"主体": "太郎", "起点": "大阪", "方向": "東京", "対象": "資料"},
        )
        assert doc.facts[1].atom == Atom.make(
            "保管する",
            {"対象": "資料", "限度": "明日"},
        )

    def test_joint_particle_and_compound_noun_phrase(self):
        jir = natural_to_jir("太郎が花子と第一会議室で作業した。")
        doc = parse_document(jir)

        assert doc.facts[0].atom == Atom.make(
            "作業する",
            {"主体": "太郎", "共同": "花子", "場所": "第一会議室"},
        )


class TestSentenceFinalModalityNormalizer:
    """V2-331: sentence-final modality normalization."""

    def test_obligation_becomes_atom_modality(self):
        jir = natural_to_jir("太郎が書類を提出すべきだ。")
        doc = parse_document(jir)

        assert doc.facts[0].atom == Atom.make(
            "提出する",
            {"主体": "太郎", "対象": "書類"},
            modality="義務",
        )
        assert doc.facts[0].value is TV.TRUE

    def test_prohibition_becomes_atom_modality(self):
        jir = natural_to_jir("太郎が書類を提出してはいけない。")
        doc = parse_document(jir)

        assert doc.facts[0].atom == Atom.make(
            "提出する",
            {"主体": "太郎", "対象": "書類"},
            modality="禁止",
        )
        assert doc.facts[0].value is TV.TRUE

    def test_unknown_presumed_true_and_presumed_false_patterns(self):
        unknown = parse_document(natural_to_jir("太郎が書類を提出するとは断言できない。"))
        presumed_true = parse_document(natural_to_jir("太郎が書類を提出するはずだ。"))
        presumed_false = parse_document(natural_to_jir("太郎が書類を提出するとは考えにくい。"))
        false_doc = parse_document(natural_to_jir("太郎が書類を提出することはない。"))

        assert unknown.facts[0].value is TV.UNKNOWN
        assert presumed_true.facts[0].value is TV.PRESUMED_TRUE
        assert presumed_false.facts[0].value is TV.PRESUMED_FALSE
        assert false_doc.facts[0].value is TV.FALSE
