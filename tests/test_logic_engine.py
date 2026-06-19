"""推論エンジンのテスト。衝突解決の各段階・推定の伝播・不足前提を固定する。"""

import pytest

from kotowake.logic.atoms import Atom
from kotowake.logic.engine import (
    Condition,
    EngineError,
    Fact,
    QuantifiedQuery,
    Rule,
    infer,
)
from kotowake.logic.trace import ConflictResolution, RuleFiring
from kotowake.logic.trace_schema import trace_to_records
from kotowake.logic.truth_values import TruthValue as TV

雨 = Atom.make("雨が降る")
中止 = Atom.make("中止", {"対象": "試合"})
仕様変更 = Atom.make("仕様変更")
遅延 = Atom.make("遅延", {"対象": "部品納入"})
短縮可能 = Atom.make("納期短縮", modality="可能")


def 規則(rule_id, cond_atom, cond_value, concl_atom, concl_value, kind="規則"):
    return Rule(rule_id, kind, (Condition(cond_atom, cond_value),), concl_atom, concl_value)


class TestForwardChaining:
    def test_simple_firing(self):
        result = infer(
            [Fact("F1", 雨, TV.TRUE)],
            [規則("R1", 雨, TV.TRUE, 中止, TV.TRUE)],
        )
        assert result.value_of(中止) is TV.TRUE
        assert any(isinstance(s, RuleFiring) and s.rule_id == "R1" for s in result.trace)

    def test_chaining(self):
        帰宅 = Atom.make("帰宅", {"主体": "観客"})
        result = infer(
            [Fact("F1", 雨, TV.TRUE)],
            [
                規則("R1", 雨, TV.TRUE, 中止, TV.TRUE),
                規則("R2", 中止, TV.TRUE, 帰宅, TV.TRUE),
            ],
        )
        assert result.value_of(帰宅) is TV.TRUE

    def test_negative_condition(self):
        result = infer(
            [Fact("F1", 仕様変更, TV.FALSE)],
            [規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE)],
        )
        assert result.value_of(短縮可能) is TV.TRUE

    def test_unfired_rule(self):
        result = infer(
            [Fact("F1", 仕様変更, TV.TRUE)],
            [規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE)],
        )
        assert result.value_of(短縮可能) is TV.UNKNOWN

    def test_unknown_fact_does_not_fire_rule(self):
        # 不明 は条件を満たさない（不明を偽に潰さない）
        result = infer(
            [Fact("F1", 仕様変更, TV.UNKNOWN)],
            [規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE)],
        )
        assert result.value_of(短縮可能) is TV.UNKNOWN


class TestConflictResolution:
    def _rules(self):
        return [
            規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE),
            規則("R2", 遅延, TV.TRUE, 短縮可能, TV.FALSE, kind="例外"),
        ]

    def _facts(self):
        return [Fact("F1", 仕様変更, TV.FALSE), Fact("F2", 遅延, TV.TRUE)]

    def test_exception_beats_rule(self):
        result = infer(self._facts(), self._rules())
        assert result.value_of(短縮可能) is TV.FALSE
        conflicts = [s for s in result.trace if isinstance(s, ConflictResolution)]
        assert conflicts and conflicts[0].reason == "例外規則の優先"
        assert conflicts[0].winners == ("R2",)

    def test_explicit_priority_overrides_exception_default(self):
        # 明示的優先宣言は例外の既定優先より強い
        result = infer(self._facts(), self._rules(), priorities={("R1", "R2")})
        assert result.value_of(短縮可能) is TV.TRUE
        conflicts = [s for s in result.trace if isinstance(s, ConflictResolution)]
        assert conflicts[0].reason == "明示的優先"

    def test_two_plain_rules_conflict_is_contradiction(self):
        rules = [
            規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE),
            規則("R2", 遅延, TV.TRUE, 短縮可能, TV.FALSE),
        ]
        result = infer(self._facts(), rules)
        assert result.value_of(短縮可能) is TV.CONTRADICTION
        conflict = next(s for s in result.trace if isinstance(s, ConflictResolution))
        assert "競合" in conflict.describe()
        assert conflict.competing == (
            ("R1", "規則", TV.TRUE),
            ("R2", "規則", TV.FALSE),
        )

    def test_contradiction_trace_record_keeps_competing_claims(self):
        rules = [
            規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE),
            規則("R2", 遅延, TV.TRUE, 短縮可能, TV.FALSE),
        ]
        result = infer(self._facts(), rules)
        records = trace_to_records(result.query(短縮可能).trace)
        conflict = next(record for record in records if record.kind == "conflict_resolution")

        assert conflict.competing == (
            ("R1", "規則", "真"),
            ("R2", "規則", "偽"),
        )
        assert "競合" in conflict.message

    def test_fact_beats_derived(self):
        facts = self._facts() + [Fact("F3", 短縮可能, TV.TRUE)]
        result = infer(facts, self._rules())
        assert result.value_of(短縮可能) is TV.TRUE
        conflicts = [s for s in result.trace if isinstance(s, ConflictResolution)]
        assert conflicts[0].reason == "事実の優先"

    def test_conflicting_facts_are_contradiction(self):
        result = infer(
            [Fact("F1", 雨, TV.TRUE), Fact("F2", 雨, TV.FALSE)], []
        )
        assert result.value_of(雨) is TV.CONTRADICTION

    def test_definite_beats_presumed(self):
        result = infer(
            [Fact("F1", 雨, TV.TRUE), Fact("F2", 雨, TV.PRESUMED_FALSE)], []
        )
        assert result.value_of(雨) is TV.TRUE

    def test_conflicting_presumptions_are_suspended(self):
        # 推定同士の衝突は 保留 であって 矛盾 ではない
        result = infer(
            [Fact("F1", 雨, TV.PRESUMED_TRUE), Fact("F2", 雨, TV.PRESUMED_FALSE)], []
        )
        assert result.value_of(雨) is TV.SUSPENDED


class TestPresumptionPropagation:
    def test_presumed_condition_weakens_conclusion(self):
        # 「雨が降るかもしれない」→ 中止も推定どまり
        result = infer(
            [Fact("F1", 雨, TV.PRESUMED_TRUE)],
            [規則("R1", 雨, TV.TRUE, 中止, TV.TRUE)],
        )
        assert result.value_of(中止) is TV.PRESUMED_TRUE
        firing = next(s for s in result.trace if isinstance(s, RuleFiring))
        assert firing.weakened

    def test_presumption_propagates_through_chain(self):
        帰宅 = Atom.make("帰宅", {"主体": "観客"})
        result = infer(
            [Fact("F1", 雨, TV.PRESUMED_TRUE)],
            [
                規則("R1", 雨, TV.TRUE, 中止, TV.TRUE),
                規則("R2", 中止, TV.TRUE, 帰宅, TV.TRUE),
            ],
        )
        assert result.value_of(帰宅) is TV.PRESUMED_TRUE


class TestMissingPremises:
    def test_missing_premises_collected(self):
        result = infer([], [
            規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE),
            規則("R2", 遅延, TV.TRUE, 短縮可能, TV.FALSE, kind="例外"),
        ])
        qr = result.query(短縮可能)
        assert qr.value is TV.UNKNOWN
        assert {m.atom for m in qr.missing} == {仕様変更, 遅延}

    def test_missing_premises_recurse_through_rules(self):
        承認 = Atom.make("承認", {"主体": "部長"})
        result = infer([], [
            規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE),
            規則("R2", 承認, TV.TRUE, 仕様変更, TV.FALSE),
        ])
        qr = result.query(短縮可能)
        assert {m.atom for m in qr.missing} == {仕様変更, 承認}

    def test_determined_goal_has_no_missing(self):
        result = infer(
            [Fact("F1", 仕様変更, TV.FALSE)],
            [規則("R1", 仕様変更, TV.FALSE, 短縮可能, TV.TRUE)],
        )
        assert result.query(短縮可能).missing == ()

    def test_backward_missing_search_returns_partially_bound_conditions(self):
        from kotowake.logic.atoms import Variable

        X = Variable("X")
        P = Variable("P")
        B = Variable("B")
        result = infer(
            [],
            [
                Rule(
                    "R1",
                    "規則",
                    (
                        Condition(Atom.make("価格", {"対象": X, "値": P}), TV.TRUE),
                        Condition(Atom.make("予算", {"対象": X, "値": B}), TV.TRUE),
                        Condition(Atom.make("以下", {"左": P, "右": B}), TV.TRUE),
                    ),
                    Atom.make("購入可能", {"対象": X}),
                    TV.TRUE,
                )
            ],
        )

        qr = result.query(Atom.make("購入可能", {"対象": "商品A"}))

        assert {m.atom for m in qr.missing} == {
            Atom.make("価格", {"対象": "商品A", "値": P}),
            Atom.make("予算", {"対象": "商品A", "値": B}),
        }


class TestTraceRelevance:
    def test_irrelevant_facts_excluded_from_query_trace(self):
        result = infer(
            [Fact("F1", 雨, TV.TRUE), Fact("F2", Atom.make("無関係"), TV.TRUE)],
            [規則("R1", 雨, TV.TRUE, 中止, TV.TRUE)],
        )
        qr = result.query(中止)
        atoms = {s.atom for s in qr.trace}
        assert Atom.make("無関係") not in atoms
        assert 雨 in atoms and 中止 in atoms


class TestVariableRules:
    """M3: 変数を含む全称規則のテスト。"""

    def test_universal_rule_fires_for_all_matches(self):
        from kotowake.logic.atoms import Variable
        X = Variable("X")
        human_pat = Atom("人間", (("主体", X),))
        die_pat = Atom("死ぬ", (("主体", X),))

        soc = Atom.make("人間", {"主体": "ソクラテス"})
        plato = Atom.make("人間", {"主体": "プラトン"})

        rules = [Rule("R1", "規則",
                       (Condition(human_pat, TV.TRUE),),
                       die_pat, TV.TRUE)]
        facts = [Fact("F1", soc, TV.TRUE),
                 Fact("F2", plato, TV.TRUE)]

        result = infer(facts, rules)
        assert result.value_of(Atom.make("死ぬ", {"主体": "ソクラテス"})) is TV.TRUE
        assert result.value_of(Atom.make("死ぬ", {"主体": "プラトン"})) is TV.TRUE

    def test_join_rule_with_shared_variable(self):
        from kotowake.logic.atoms import Variable
        X = Variable("X")
        Y = Variable("Y")
        Z = Variable("Z")
        parent_xy = Atom("親", (("主体", X), ("対象", Y)))
        parent_yz = Atom("親", (("主体", Y), ("対象", Z)))
        grand_xy = Atom("祖父母", (("主体", X), ("対象", Z)))

        rules = [Rule("R1", "規則",
                       (Condition(parent_xy, TV.TRUE),
                        Condition(parent_yz, TV.TRUE)),
                       grand_xy, TV.TRUE)]
        facts = [Fact("F1", Atom.make("親", {"主体": "太郎", "対象": "花子"}), TV.TRUE),
                 Fact("F2", Atom.make("親", {"主体": "花子", "対象": "一郎"}), TV.TRUE)]

        result = infer(facts, rules)
        assert result.value_of(Atom.make("祖父母", {"主体": "太郎", "対象": "一郎"})) is TV.TRUE

    def test_variable_rule_can_chain_through_derived_fact(self):
        from kotowake.logic.atoms import Variable
        X = Variable("X")
        a_pat = Atom("A", (("主体", X),))
        b_pat = Atom("B", (("主体", X),))
        c_pat = Atom("C", (("主体", X),))

        rules = [
            Rule("R1", "規則", (Condition(a_pat, TV.TRUE),), b_pat, TV.TRUE),
            Rule("R2", "規則", (Condition(a_pat, TV.TRUE), Condition(b_pat, TV.TRUE)), c_pat, TV.TRUE),
        ]
        result = infer([Fact("F1", Atom.make("A", {"主体": "t"}), TV.TRUE)], rules)

        assert result.value_of(Atom.make("B", {"主体": "t"})) is TV.TRUE
        assert result.value_of(Atom.make("C", {"主体": "t"})) is TV.TRUE

    def test_modality_is_part_of_variable_rule_match(self):
        from kotowake.logic.atoms import Variable
        X = Variable("X")
        need_pat = Atom("必要", (("主体", X),))
        action_pat = Atom("行動", (("主体", X),))
        modal_fact = Atom.make("必要", {"主体": "太郎"}, modality="可能")

        result = infer(
            [Fact("F1", modal_fact, TV.TRUE)],
            [Rule("R1", "規則", (Condition(need_pat, TV.TRUE),), action_pat, TV.TRUE)],
        )

        assert result.value_of(Atom.make("行動", {"主体": "太郎"})) is TV.UNKNOWN


class TestQuantifiersClosedWorldAndFocus:
    """L4/L5: 量化、閉世界、未証明条件、排他的限定。"""

    def test_existential_query_is_true_when_one_ground_match_is_true(self):
        from kotowake.logic.atoms import Variable

        X = Variable("X")
        result = infer(
            [
                Fact("F1", Atom.make("提出する", {"主体": "太郎"}), TV.TRUE),
                Fact("F2", Atom.make("提出する", {"主体": "花子"}), TV.FALSE),
            ],
            [],
        )

        query = result.query(Atom.make("提出する", {"主体": X}))

        assert query.value is TV.TRUE
        assert query.atom.predicate == "存在"

    def test_quantified_exists_uses_declared_domain(self):
        from kotowake.logic.atoms import Variable

        X = Variable("X")
        result = infer(
            [
                Fact("D1", Atom.make("人", {"主体": "太郎"}), TV.TRUE),
                Fact("D2", Atom.make("人", {"主体": "花子"}), TV.TRUE),
                Fact("F1", Atom.make("提出する", {"主体": "太郎"}), TV.TRUE),
                Fact("F2", Atom.make("提出する", {"主体": "花子"}), TV.FALSE),
            ],
            [],
        )
        query = QuantifiedQuery(
            "Q1",
            "存在",
            X,
            "人",
            Atom.make("提出する", {"主体": X}),
            TV.TRUE,
        )

        assert result.query_quantified(query).value is TV.TRUE

    def test_quantified_forall_is_false_when_one_domain_member_opposes(self):
        from kotowake.logic.atoms import Variable

        X = Variable("X")
        result = infer(
            [
                Fact("D1", Atom.make("人", {"主体": "太郎"}), TV.TRUE),
                Fact("D2", Atom.make("人", {"主体": "花子"}), TV.TRUE),
                Fact("F1", Atom.make("提出する", {"主体": "太郎"}), TV.TRUE),
                Fact("F2", Atom.make("提出する", {"主体": "花子"}), TV.FALSE),
            ],
            [],
        )
        query = QuantifiedQuery(
            "Q1",
            "全称",
            X,
            "人",
            Atom.make("提出する", {"主体": X}),
            TV.TRUE,
        )

        assert result.query_quantified(query).value is TV.FALSE

    def test_closed_world_rule_derives_false_from_not_proven_true(self):
        from kotowake.logic.atoms import Variable

        X = Variable("X")
        human = Atom.make("人", {"主体": X})
        submitted = Atom.make("提出する", {"主体": X})

        result = infer(
            [
                Fact("D1", Atom.make("人", {"主体": "太郎"}), TV.TRUE),
                Fact("D2", Atom.make("人", {"主体": "花子"}), TV.TRUE),
                Fact("F1", Atom.make("提出する", {"主体": "太郎"}), TV.TRUE),
            ],
            [
                Rule(
                    "C1",
                    "閉世界",
                    (
                        Condition(human, TV.TRUE),
                        Condition(submitted, TV.TRUE, mode="naf"),
                    ),
                    submitted,
                    TV.FALSE,
                )
            ],
        )

        assert result.value_of(Atom.make("提出する", {"主体": "太郎"})) is TV.TRUE
        assert result.value_of(Atom.make("提出する", {"主体": "花子"})) is TV.FALSE

    def test_focus_only_rule_excludes_other_domain_members(self):
        from kotowake.jir.parser import parse_document

        doc = parse_document(
            "\n".join(
                [
                    "事実 D1: 人(主体=太郎)",
                    "事実 D2: 人(主体=花子)",
                    "限定 F1: 入室する(主体=太郎) = 真 only 主体 in 人",
                ]
            )
        )
        facts, rules, priorities = doc.to_logic()
        result = infer(facts, rules, priorities)

        assert result.value_of(Atom.make("入室する", {"主体": "太郎"})) is TV.TRUE
        assert result.value_of(Atom.make("入室する", {"主体": "花子"})) is TV.FALSE

    def test_focus_only_beats_plain_derived_rule(self):
        from kotowake.jir.parser import parse_document

        doc = parse_document(
            "\n".join(
                [
                    "事実 D1: 人(主体=太郎)",
                    "事実 D2: 人(主体=花子)",
                    "規則 R1: もし 人(主体=?X)=真 ならば 入室する(主体=?X)=真",
                    "限定 F1: 入室する(主体=太郎) = 真 only 主体 in 人",
                ]
            )
        )
        facts, rules, priorities = doc.to_logic()
        result = infer(facts, rules, priorities)

        assert result.value_of(Atom.make("入室する", {"主体": "花子"})) is TV.FALSE

    def test_variable_rule_requires_exact_role_signature(self):
        from kotowake.logic.atoms import Variable
        X = Variable("X")
        receive_pat = Atom("受領", (("主体", X),))
        action_pat = Atom("行動", (("主体", X),))
        richer_fact = Atom.make("受領", {"主体": "太郎", "対象": "本"})

        result = infer(
            [Fact("F1", richer_fact, TV.TRUE)],
            [Rule("R1", "規則", (Condition(receive_pat, TV.TRUE),), action_pat, TV.TRUE)],
        )

        assert result.value_of(Atom.make("行動", {"主体": "太郎"})) is TV.UNKNOWN

    def test_derived_fact_survives_negative_dependency(self):
        # 以前のM3実装では、否定条件を持つ後続規則があると前段で導出したBが消えた。
        A = Atom.make("A")
        B = Atom.make("B")
        D = Atom.make("D")
        rules = [
            Rule("R1", "規則", (Condition(A, TV.TRUE),), B, TV.TRUE),
            Rule("R2", "規則", (Condition(B, TV.FALSE),), D, TV.TRUE),
        ]

        result = infer([Fact("F1", A, TV.TRUE)], rules)

        assert result.value_of(B) is TV.TRUE
        assert result.value_of(D) is TV.UNKNOWN


class TestDivergence:
    def test_self_defeating_fact_converges_because_facts_win(self):
        # 「もし雨なら雨でない」: 事実が導出に優先するため矛盾せず収束する
        rule = 規則("R1", 雨, TV.TRUE, 雨, TV.FALSE)
        result = infer([Fact("F1", 雨, TV.TRUE)], [rule])
        assert result.value_of(雨) is TV.TRUE

    def test_oscillating_rules_converge_with_accumulation(self):
        # R1 が A=真 を導き、例外 R2 が A=真 から A=偽 を導く。
        # M3 の累積方式では例外が規則に勝ち A=偽 に収束する（振動しない）
        準備 = Atom.make("準備")
        A = Atom.make("A")
        rules = [
            規則("R1", 準備, TV.TRUE, A, TV.TRUE),
            規則("R2", A, TV.TRUE, A, TV.FALSE, kind="例外"),
        ]
        result = infer([Fact("F1", 準備, TV.TRUE)], rules)
        # 例外 R2 が規則 R1 に優先 → A=偽
        assert result.value_of(A) is TV.FALSE
