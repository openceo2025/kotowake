"""G2 完了条件1・2。

1. スクランブル文が同一ベクトルに落ちる（語順自由 = 束ねの可換性の帰結）
2. 束縛されていない役割が逆束縛の失敗として検出される（穴の同定）
"""

import pytest

from kotowake.jir.ast import AstDocument
from kotowake.vector.codebook import Codebook
from kotowake.vector.encode import STRUCTURAL_KEYS, AstEncoder
from kotowake.vector.hyper import noise_floor, similarity

D = 512

BASE = "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真"
# 引数順を入れ替えたもの（AST は roles を正準化するので同じ内容になる）
SCRAMBLED = [
    "事実 F1: 渡す(対象=本, 相手=花子, 主体=太郎) = 真",
    "事実 F1: 渡す(相手=花子, 主体=太郎, 対象=本) = 真",
    "事実 F1: 渡す(対象=本, 主体=太郎, 相手=花子) = 真",
]


def encoder(**kwargs) -> AstEncoder:
    return AstEncoder(dimension=D, **kwargs)


class TestWordOrderInvariance:
    """完了条件1: 語順違いが同一ベクトルへ落ちる。"""

    def test_argument_order_is_bit_identical(self):
        enc = encoder()
        base = enc.encode_jir(BASE)
        for variant in SCRAMBLED:
            assert enc.encode_jir(variant) == base

    def test_statement_id_does_not_matter(self):
        enc = encoder()
        a = enc.encode_jir(BASE)
        b = enc.encode_jir(BASE.replace("F1", "F99"))
        assert a == b

    def test_statement_order_is_bit_identical(self):
        enc = encoder()
        a = enc.encode_jir(
            "事実 F1: 提出する(主体=佐藤) = 真\n事実 F2: 承認する(主体=鈴木) = 真"
        )
        b = enc.encode_jir(
            "事実 F1: 承認する(主体=鈴木) = 真\n事実 F2: 提出する(主体=佐藤) = 真"
        )
        assert a == b

    def test_different_content_gives_different_vector(self):
        enc = encoder()
        base = enc.encode_jir(BASE)
        swapped = enc.encode_jir("事実 F1: 渡す(主体=花子, 対象=本, 相手=太郎) = 真")
        assert base != swapped
        # 役割の入れ替えは「別の意味」として離れていること
        assert similarity(base, swapped) < 0.7

    def test_truth_value_change_is_visible(self):
        enc = encoder()
        positive = enc.encode_jir(BASE)
        negative = enc.encode_jir(BASE.replace("= 真", "= 偽"))
        assert positive != negative

    def test_predicate_change_is_visible(self):
        enc = encoder()
        a = enc.encode_jir(BASE)
        b = enc.encode_jir(BASE.replace("渡す", "受け取る"))
        assert similarity(a, b) < 0.9


class TestRoleFillerRecovery:
    """束縛された役割は逆束縛で取り出せる。"""

    def test_recovers_each_role(self):
        enc = encoder()
        atom = AstDocument.from_jir_text(BASE).facts[0].literal.atom
        vector = enc.encode_atom(atom)
        for role, expected in (("主体", "太郎"), ("対象", "本"), ("相手", "花子")):
            recall = enc.probe_role(vector, role)
            assert recall.resolved, recall.describe()
            assert recall.symbol == expected

    def test_recovers_predicate(self):
        enc = encoder()
        vector = enc.encode_jir(BASE)
        atom_vector = enc.encode_atom(
            AstDocument.from_jir_text(BASE).facts[0].literal.atom
        )
        recall = enc.probe_predicate(atom_vector)
        assert recall.resolved
        assert recall.symbol == "渡す"

    def test_recovers_truth_value(self):
        enc = encoder()
        literal = AstDocument.from_jir_text(BASE).facts[0].literal
        recall = enc.probe_truth(enc.encode_literal(literal))
        assert recall.resolved
        assert recall.symbol == "真"

    def test_recovers_modality(self):
        enc = encoder()
        doc = AstDocument.from_jir_text("事実 F1: 納期短縮(可能) = 真")
        vector = enc.encode_atom(doc.facts[0].literal.atom)
        from kotowake.vector.encode import KEY_MODALITY

        recall = enc.probe_role(vector, KEY_MODALITY)
        assert recall.resolved
        assert recall.symbol == "可能"


class TestHoleDetection:
    """完了条件2: 束縛されていない役割は逆束縛の失敗として出る。"""

    def test_absent_role_is_a_hole(self):
        enc = encoder()
        atom = AstDocument.from_jir_text(BASE).facts[0].literal.atom
        vector = enc.encode_atom(atom)
        # 「場所」は束縛されていない
        enc.codebook.add("場所")
        recall = enc.probe_role(vector, "場所")
        assert recall.is_hole, recall.describe()

    def test_hole_description_is_explanatory(self):
        enc = encoder()
        vector = enc.encode_atom(
            AstDocument.from_jir_text(BASE).facts[0].literal.atom
        )
        enc.codebook.add("場所")
        assert "穴" in enc.probe_role(vector, "場所").describe()

    def test_zero_pronoun_case(self):
        """主体が省略された文では、主体が穴として出る。"""
        enc = encoder()
        full = AstDocument.from_jir_text(BASE).facts[0].literal.atom
        elided = AstDocument.from_jir_text(
            "事実 F1: 渡す(対象=本, 相手=花子) = 真"
        ).facts[0].literal.atom

        enc.encode_atom(full)  # codebook に 太郎 を載せる
        vector = enc.encode_atom(elided)

        assert enc.probe_role(vector, "対象").resolved
        assert enc.probe_role(vector, "主体").is_hole

    def test_resolved_scores_are_far_above_the_floor(self):
        enc = encoder()
        vector = enc.encode_atom(
            AstDocument.from_jir_text(BASE).facts[0].literal.atom
        )
        recall = enc.probe_role(vector, "主体")
        assert recall.score > noise_floor(D) * 8

    def test_empty_codebook_reports_hole(self):
        enc = AstEncoder(dimension=D, codebook=Codebook(dimension=D))
        vector = enc.encode_atom(
            AstDocument.from_jir_text(BASE).facts[0].literal.atom
        )
        recall = enc.codebook.recall(vector, candidates=[])
        assert recall.is_hole


class TestCodebook:
    def test_structural_keys_registered(self):
        enc = encoder()
        for key in STRUCTURAL_KEYS:
            assert key in enc.codebook

    def test_encoding_registers_symbols(self):
        enc = encoder()
        enc.encode_jir(BASE)
        for symbol in ("渡す", "太郎", "本", "花子", "主体", "真"):
            assert symbol in enc.codebook

    def test_shared_codebook_makes_vectors_comparable(self):
        shared = Codebook(dimension=D)
        a = AstEncoder(dimension=D, codebook=shared).encode_jir(BASE)
        b = AstEncoder(dimension=D, codebook=shared).encode_jir(BASE)
        assert a == b

    def test_recall_is_deterministic(self):
        enc = encoder()
        vector = enc.encode_atom(
            AstDocument.from_jir_text(BASE).facts[0].literal.atom
        )
        assert enc.probe_role(vector, "主体") == enc.probe_role(vector, "主体")


class TestRulesAndQueries:
    def test_rule_encodes_conditions_and_conclusion(self):
        enc = encoder()
        a = enc.encode_jir("規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真")
        b = enc.encode_jir("規則 R1: もし 仕様変更()=真 ならば 納期短縮(可能)=真")
        assert a != b

    def test_condition_order_does_not_matter(self):
        enc = encoder()
        a = enc.encode_jir("規則 R1: もし A() かつ B() ならば C()")
        b = enc.encode_jir("規則 R1: もし B() かつ A() ならば C()")
        assert a == b

    def test_rule_and_exception_differ(self):
        enc = encoder()
        a = enc.encode_jir("規則 R1: もし A() ならば B()")
        b = enc.encode_jir("例外 R1: もし A() ならば B()")
        assert a != b

    def test_query_is_encoded(self):
        enc = encoder()
        with_query = enc.encode_jir(BASE + "\n質問 Q1: 渡す(主体=太郎) = ?")
        without = enc.encode_jir(BASE)
        assert with_query != without

    def test_empty_document_is_zero(self):
        from kotowake.vector.hyper import magnitude

        assert magnitude(encoder().encode_jir("")) == 0.0
