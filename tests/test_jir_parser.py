"""JIR テキストパーサのテスト。"""

import pytest

from kotowake.jir.parser import JirParseError, parse_document
from kotowake.jir.validator import ERROR, WARNING, JirValidationError, assert_valid, validate
from kotowake.logic.atoms import Atom
from kotowake.logic.truth_values import TruthValue as TV


class TestParser:
    def test_fact(self):
        doc = parse_document("事実 F1: 渡す(主体=太郎, 相手=花子, 対象=本)")
        f = doc.facts[0]
        assert f.stmt_id == "F1"
        assert f.atom == Atom.make("渡す", {"主体": "太郎", "相手": "花子", "対象": "本"})
        assert f.value is TV.TRUE  # 真理値省略時は 真

    def test_fact_with_truth_value(self):
        doc = parse_document("事実 F1: 仕様変更() = 偽")
        assert doc.facts[0].value is TV.FALSE

    def test_rule_with_multiple_conditions(self):
        doc = parse_document(
            "規則 R1: もし 仕様変更()=偽 かつ 承認(主体=部長)=真 ならば 納期短縮(可能)=真"
        )
        r = doc.rules[0]
        assert r.kind == "規則"
        assert len(r.conditions) == 2
        assert r.conditions[0].atom == Atom.make("仕様変更")
        assert r.conditions[0].expected is TV.FALSE
        assert r.conclusion == Atom.make("納期短縮", modality="可能")
        assert r.value is TV.TRUE

    def test_exception_kind(self):
        doc = parse_document("例外 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽")
        assert doc.rules[0].kind == "例外"

    def test_priority(self):
        doc = parse_document("優先: R2 > R1")
        p = doc.priorities[0]
        assert (p.higher, p.lower) == ("R2", "R1")

    def test_query(self):
        doc = parse_document("質問 Q1: 納期短縮(可能) = ?")
        assert doc.queries[0].atom == Atom.make("納期短縮", modality="可能")

    def test_fullwidth_characters_normalized(self):
        doc = parse_document("事実 F1: 渡す（主体＝太郎、対象＝本）＝ 偽")
        assert doc.facts[0].atom == Atom.make("渡す", {"主体": "太郎", "対象": "本"})
        assert doc.facts[0].value is TV.FALSE

    def test_comments_and_blank_lines_ignored(self):
        doc = parse_document("# コメント\n\n事実 F1: 雨が降る()\n")
        assert len(doc.facts) == 1

    def test_arg_order_normalized(self):
        a = parse_document("事実 F1: 渡す(主体=太郎, 対象=本)").facts[0].atom
        b = parse_document("事実 F2: 渡す(対象=本, 主体=太郎)").facts[0].atom
        assert a == b

    def test_error_has_line_number(self):
        with pytest.raises(JirParseError) as ei:
            parse_document("事実 F1: 雨が降る()\nこれは解釈できない行")
        assert ei.value.line_no == 2

    def test_unknown_truth_value_rejected(self):
        with pytest.raises(JirParseError):
            parse_document("事実 F1: 雨が降る() = たぶん")

    def test_malformed_rule_rejected(self):
        with pytest.raises(JirParseError):
            parse_document("規則 R1: 仕様変更()=偽 ならば 納期短縮(可能)=真")  # もし がない

    def test_bare_token_that_is_not_modality_rejected(self):
        with pytest.raises(JirParseError):
            parse_document("事実 F1: 渡す(太郎)")

    def test_rule_condition_can_use_negation_as_failure_marker(self):
        doc = parse_document(
            "規則 R1: もし 人(主体=?X)=真 かつ 未証明 提出する(主体=?X)=真 ならば 提出する(主体=?X)=偽"
        )

        assert doc.rules[0].conditions[1].is_naf

    def test_quantified_query(self):
        doc = parse_document(
            "量化 Q1: 全称 ?X in 人: 提出する(主体=?X, 対象=書類) = 真"
        )
        q = doc.quantified_queries[0]

        assert q.stmt_id == "Q1"
        assert q.quantifier == "全称"
        assert str(q.variable) == "?X"
        assert q.domain_predicate == "人"
        assert q.expected is TV.TRUE

    def test_focus_only(self):
        doc = parse_document(
            "限定 F1: 入室する(主体=太郎) = 真 only 主体 in 人"
        )
        focus = doc.focuses[0]

        assert focus.operator == "only"
        assert focus.role == "主体"
        assert focus.domain_predicate == "人"

    def test_focus_kind_is_preserved_when_rendered(self):
        doc = parse_document("焦点 F1: 入室する(主体=太郎) = 真 こそ")

        assert doc.focuses[0].kind == "焦点"
        assert doc.render() == "焦点 F1: 入室する(主体=太郎) = 真 こそ"

    def test_closed_world_declaration(self):
        doc = parse_document("閉世界 C1: 提出する(主体=?X) in 人")
        closed = doc.closed_worlds[0]

        assert closed.stmt_id == "C1"
        assert str(closed.variable) == "?X"
        assert closed.domain_predicate == "人"


class TestValidator:
    def test_duplicate_id_is_error(self):
        doc = parse_document("事実 F1: 雨が降る()\n事実 F1: 風が吹く()")
        assert any(i.level == ERROR for i in validate(doc))

    def test_duplicate_against_known_ids(self):
        doc = parse_document("事実 F1: 雨が降る()")
        with pytest.raises(JirValidationError):
            assert_valid(doc, known_ids={"F1"})

    def test_priority_must_reference_known_rule(self):
        doc = parse_document("優先: R9 > R8")
        issues = validate(doc)
        assert sum(1 for i in issues if i.level == ERROR) == 2

    def test_priority_with_known_rule_ids_across_turns(self):
        doc = parse_document("優先: R2 > R1")
        assert validate(doc, known_rule_ids={"R1", "R2"}) == []

    def test_contradiction_cannot_be_asserted(self):
        doc = parse_document("事実 F1: 雨が降る() = 矛盾")
        assert any(i.level == ERROR for i in validate(doc))

    def test_unknown_can_be_asserted(self):
        # 「とは限らない」は 不明 の主張として正当（AGENTS.md §17 Case 4）
        doc = parse_document("事実 P1: 渡す(主体=太郎) = 不明")
        assert [i for i in validate(doc) if i.level == ERROR] == []

    def test_unknown_role_is_warning_not_error(self):
        doc = parse_document("事実 F1: 渡す(誰か=太郎)")
        issues = validate(doc)
        assert any(i.level == WARNING for i in issues)
        assert not any(i.level == ERROR for i in issues)

    def test_presumed_condition_is_error(self):
        doc = parse_document("規則 R1: もし 雨が降る()=推定真 ならば 中止()=真")
        assert any(i.level == ERROR for i in validate(doc))

    def test_rule_conclusion_variable_must_be_bound_by_condition(self):
        doc = parse_document(
            "規則 R1: もし 人間(主体=?X)=真 ならば 死ぬ(主体=?Y)=真"
        )
        issues = validate(doc)
        assert any("条件で束縛されていません" in i.message for i in issues)

    def test_rule_conclusion_variable_bound_by_condition_is_valid(self):
        doc = parse_document(
            "規則 R1: もし 人間(主体=?X)=真 ならば 死ぬ(主体=?X)=真"
        )
        assert [i for i in validate(doc) if i.level == ERROR] == []

    def test_naf_variable_must_be_bound_by_positive_condition(self):
        doc = parse_document(
            "規則 R1: もし 未証明 提出する(主体=?X)=真 ならば 提出する(主体=?X)=偽"
        )
        issues = validate(doc)

        assert any("未証明条件の変数" in i.message for i in issues)

    def test_quantified_variable_must_appear_in_atom(self):
        doc = parse_document("量化 Q1: 存在 ?X in 人: 提出する(主体=太郎) = 真")
        issues = validate(doc)

        assert any("量化変数" in i.message for i in issues)

    def test_exclusive_focus_requires_domain(self):
        doc = parse_document("限定 F1: 入室する(主体=太郎) = 真 only")
        issues = validate(doc)

        assert any("排他的限定" in i.message for i in issues)

    def test_constraint_variables_must_be_bound_by_non_constraint_condition(self):
        doc = parse_document(
            "規則 R1: もし 以下(左=?P, 右=100)=真 ならば 購入可能(対象=商品A)=真"
        )
        issues = validate(doc)

        assert any("制約条件の変数" in i.message for i in issues)

    def test_bound_constraint_condition_is_valid(self):
        doc = parse_document(
            "規則 R1: もし 価格(対象=?X, 値=?P)=真 かつ 以下(左=?P, 右=100)=真 ならば 購入可能(対象=?X)=真"
        )

        assert [i for i in validate(doc) if i.level == ERROR] == []
