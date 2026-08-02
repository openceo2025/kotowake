"""残差分類が canonical AST を通り、早期終了しないことを固定する。

二度直している。

1. P4-101: 命題種別の配列で打ち切り、併存する誤りを数えなかった
2. P4-102 初版: 打ち切りはやめたが、JIR を正規表現で再解析していた
   （「canonical AST 監査」と書きながら AST を通していない）

ここでは `AstDocument` の型付きノードから断面を取る。
"""

import pytest

from kotowake.evaluation.residual_audit import (
    AstUnavailable,
    differing_facets,
    document_of,
    facets_of,
    primary_category,
    surface_presence,
)

FACT = "事実 F1: 確認する(主体=前田, 対象=帳簿) = 真"
QUESTION = "質問 Q1: 確認する(主体=前田, 対象=帳簿) = ?"


class TestItGoesThroughTheRealAst:
    def test_facets_come_from_a_parsed_document(self):
        document = document_of(FACT)
        assert document.facts, "AST の型付きノードを通っていない"

    def test_unparseable_input_raises_rather_than_being_misread(self):
        # 正規表現なら黙って何かを返してしまう。parse 失敗は失敗として出す。
        with pytest.raises(AstUnavailable):
            facets_of("事実 F1: (((壊れた")

    def test_empty_input_raises(self):
        with pytest.raises(AstUnavailable):
            facets_of("")


class TestIdsAndOrderAreNotSemantic:
    def test_statement_ids_do_not_matter(self):
        a = "事実 F1: 確認する(主体=前田) = 真"
        b = "事実 F9: 確認する(主体=前田) = 真"
        assert facets_of(a) == facets_of(b)
        assert primary_category(a, b) == "16_断面では差が出ない"

    def test_statement_order_does_not_matter(self):
        a = f"{FACT}\n{QUESTION}"
        b = f"{QUESTION}\n{FACT}"
        assert facets_of(a) == facets_of(b)
        assert primary_category(a, b) == "16_断面では差が出ない"

    def test_role_order_within_an_atom_does_not_matter(self):
        a = "事実 F1: 確認する(主体=前田, 対象=帳簿) = 真"
        b = "事実 F1: 確認する(対象=帳簿, 主体=前田) = 真"
        assert facets_of(a) == facets_of(b)


class TestParseFailureIsItsOwnCategory:
    """parse できないものを「述語が違う」と分類してはならない。原因が違う。"""

    def test_a_broken_prediction_is_categorised_separately(self):
        category = primary_category(FACT, "事実 F1: (((")
        assert "parse/validate 失敗" in category
        assert "述語" not in category

    def test_an_empty_prediction_is_its_own_category(self):
        assert primary_category(FACT, "") == "1_規則層が何も出せない"


class TestNoEarlyTermination:
    def test_a_kind_difference_does_not_hide_a_predicate_difference(self):
        gold = f"{FACT}\n{QUESTION}"
        predicted = "事実 F1: 点検する(主体=山田, 対象=帳簿) = 真"
        labels = differing_facets(gold, predicted)
        assert "命題種別ごとの件数" in labels
        assert "述語" in labels, "種別差で打ち切られている"
        assert "役割値" in labels, "種別差で打ち切られている"

    def test_facets_are_empty_when_either_side_cannot_parse(self):
        # 比較が成立しないことを、差が無いことと混同しない。
        # primary_category が別カテゴリで受ける。
        assert differing_facets(FACT, "事実 F1: (((") == []
        assert "parse/validate 失敗" in primary_category(FACT, "事実 F1: (((")


class TestPrimaryCategoryIsExclusive:
    def test_a_pure_predicate_difference(self):
        predicted = "事実 F1: 点検する(主体=前田, 対象=帳簿) = 真"
        assert primary_category(FACT, predicted) == "6_述語の不一致"

    def test_a_pure_role_value_difference(self):
        predicted = "事実 F1: 確認する(主体=山田, 対象=帳簿) = 真"
        assert primary_category(FACT, predicted) == "8_役割値の不一致"

    def test_a_pure_role_name_difference(self):
        predicted = "事実 F1: 確認する(主体=前田, 相手=帳簿) = 真"
        assert primary_category(FACT, predicted) == "7_役割名の不一致"

    def test_a_pure_truth_value_difference(self):
        predicted = "事実 F1: 確認する(主体=前田, 対象=帳簿) = 偽"
        assert primary_category(FACT, predicted) == "10_真理値・モダリティの不一致"

    def test_role_names_and_values_are_separate_from_their_binding(self):
        # 名前も値も揃っているが、対応が入れ替わっている。
        # 一つの `役割値` にまとめていた頃は、この違いを名指しできなかった。
        gold = "事実 F1: 渡す(主体=太郎, 相手=花子) = 真"
        predicted = "事実 F1: 渡す(主体=花子, 相手=太郎) = 真"
        assert primary_category(gold, predicted).startswith("9_役割の割当が違う")

    def test_a_statement_count_difference(self):
        assert primary_category(f"{FACT}\n{QUESTION}", FACT) == "4_命題数の不一致"

    def test_a_kind_difference_with_the_same_count(self):
        gold = "規則 R1: もし 会員() = 真 ならば 割引() = 真"
        predicted = "事実 F1: 会員() = 真"
        assert primary_category(gold, predicted) == "5_命題種別の不一致（件数は同じ）"


class TestFacetExtraction:
    def test_modality_is_captured(self):
        found = facets_of("事実 F1: 提出する(主体=A, 義務) = 真")
        assert found.modalities["義務"] == 1

    def test_rule_conditions_and_conclusions_are_separated(self):
        found = facets_of("規則 R1: もし 会員() = 真 ならば 割引() = 真")
        assert len(found.rule_conditions) == 1
        assert len(found.rule_conclusions) == 1

    def test_variables_are_not_counted_as_predicates(self):
        line = "規則 R1: もし 会員(主体=?X) = 真 ならば 割引(主体=?X) = 真"
        assert "?X" not in facets_of(line).predicates


class TestSurfacePresenceOnlyClaimsPresence:
    """「導出可能」は主張しない。表層にあるかだけを言う。

    以前は「文に『た』や『する』があれば導出可能」と分類していたが、
    ほとんどの日本語文がその条件を満たすので何も言っていない。
    """

    def test_values_present_in_the_surface(self):
        assert (
            surface_presence("前田が帳簿を確認した。", FACT)
            == "役割値がすべて表層にある"
        )

    def test_values_absent_from_the_surface(self):
        assert (
            surface_presence("何かが起きた。", FACT) == "表層に無い役割値がある"
        )

    def test_it_does_not_claim_derivability(self):
        # 「た」があるだけで導出可能とは言わない。
        result = surface_presence("何かが起きた。", FACT)
        assert "導出可能" not in result
