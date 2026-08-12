"""入力に根拠を持つ型付き候補（G2）。

## 何を候補にしてよいか

```text
してよい      役割名の付け替え・複合名詞と項の切り分け・様相の付け先
してはならない 真理値 / 否定 / 条件構造 / 優先度（AGENTS.md §19.3）
```

真理値をここで動かせば、推論を候補生成に渡したことになる。
「不明」を「偽」にする候補が一つでも混ざれば、順位づけがそれを選びうる。

## 根拠

役割の候補は、**その値が入力でどの助詞に付いていたか**から作る。
根拠の無い候補は、正解を含む確率より順位づけを難しくする害の方が大きい。

例は評価集合に無い語で作る。
"""

import pytest

from kotowake.jir.annotation_contract import conforms
from kotowake.v2.typed_candidates import (
    is_stative,
    ni_values,
    particle_after,
    role_inject,
    role_relabel,
    typed_candidates,
)


class TestGrounding:
    def test_it_reads_the_particle_from_the_input(self):
        assert particle_after("整備士が発電機を停止した。", "整備士") == "が"
        assert particle_after("整備士が発電機を停止した。", "発電機") == "を"
        assert particle_after("資材を旧倉庫から搬出した。", "旧倉庫") == "から"

    def test_a_value_not_in_the_input_has_no_particle(self):
        assert particle_after("整備士が発電機を停止した。", "配電盤") == ""

    def test_no_candidate_without_grounding(self):
        # 値が入力に無ければ役割の候補を出さない。推測で役割を振らない。
        out = role_relabel("何も書いていない。", "事実 F1: 停止(主体=配電盤) = 真")
        assert out == []

    def test_an_unambiguous_particle_yields_no_alternative(self):
        # 「を」は対象に一義。候補を出せば順位づけを無駄に難しくする。
        out = role_relabel("整備士が発電機を停止した。", "事実 F1: 停止(対象=発電機) = 真")
        assert all("対象 ->" not in c.detail for c in out)

    def test_ni_inventory_includes_all_r3_roles(self):
        out = role_relabel(
            "端末Kが規格Zに適合した。",
            "事実 F1: 適合(相手=規格Z) = 真",
        )
        details = {c.detail for c in out}
        assert "適合: 相手 -> 対象" in details
        assert "適合: 相手 -> 主体" in details

    def test_ni_value_can_be_injected_when_the_rule_lost_the_argument(self):
        text = "端末Kが規格Zに適合した。端末Kは規格Zに適合したか。"
        jir = (
            "事実 F1: 適合(主体=端末K) = 真\n"
            "質問 Q1: 適合(主体=端末K) = ?"
        )
        assert ni_values(text) == ("規格Z",)
        out = role_inject(text, jir)
        assert any("適合(主体=端末K, 対象=規格Z)" in c.jir for c in out)

    def test_injection_is_fail_closed_without_ni_evidence(self):
        out = role_inject(
            "端末Kが規格Zを確認した。",
            "事実 F1: 確認(主体=端末K) = 真",
        )
        assert out == []


class TestStativeSubjects:
    """状態述語に付く「が」は動作主ではなく主題である。"""

    def test_a_state_predicate_is_recognised(self):
        assert is_stative("入場券が有効なら入館できる。", "有効")

    def test_a_verbal_predicate_is_not(self):
        assert not is_stative("警報器が作動した場合は退避する。", "作動")

    def test_the_subject_of_a_state_predicate_may_be_a_theme(self):
        out = role_relabel("入場券が有効だ。", "事実 F1: 有効(主体=入場券) = 真")
        assert any("有効(対象=入場券)" in c.jir for c in out)

    def test_the_subject_of_an_event_predicate_is_not_moved(self):
        out = role_relabel("警報器が作動した。", "事実 F1: 作動(主体=警報器) = 真")
        assert all("作動(対象=警報器)" not in c.jir for c in out)

    def test_inherited_subject_is_not_relabelled_in_a_later_conclusion(self):
        text = "確認結果では、資料に監査員が関連記録接続業務をした場合、記録確認が必要である。"
        jir = (
            "規則 R1: もし 関連記録接続業務(主体=監査員, 相手=資料) = 真 ならば "
            "記録確認(主体=監査員) = 真"
        )
        out = role_relabel(text, jir)
        assert all("記録確認(対象=監査員)" not in c.jir for c in out)


class TestDocumentWideRelabelling:
    """項構造は述語の性質であって、出現箇所の性質ではない。"""

    JIR = (
        "規則 R1: もし 有効(主体=入場券) = 真 ならば 入館(方向=別館, 可能) = 真\n"
        "事実 F1: 有効(主体=入場券) = 真\n"
        "質問 Q1: 入館(方向=別館, 可能) = ?"
    )
    TEXT = "入場券が有効なら別館へ入館できる。入場券は有効だ。別館へ入館できるか。"

    def test_one_operation_moves_every_occurrence(self):
        out = role_relabel(self.TEXT, self.JIR)
        moved = [c for c in out if "有効(対象=入場券)" in c.jir]
        assert moved
        assert "有効(主体=入場券)" not in moved[0].jir

    def test_the_goal_particle_offers_a_place(self):
        out = role_relabel(self.TEXT, self.JIR)
        assert any("入館(場所=別館, 可能)" in c.jir for c in out)


class TestComposition:
    """1 編集では届かない。"""

    JIR = (
        "規則 R1: もし 有効(主体=入場券) = 真 ならば 入館(方向=別館, 可能) = 真\n"
        "事実 F1: 有効(主体=入場券) = 真\n"
        "質問 Q1: 入館(方向=別館, 可能) = ?"
    )
    TEXT = "入場券が有効なら別館へ入館できる。入場券は有効だ。別館へ入館できるか。"

    def test_two_operations_compose(self):
        pool = typed_candidates(self.TEXT, self.JIR, max_candidates=64)
        both = [
            c for c in pool
            if "有効(対象=入場券)" in c.jir and "入館(場所=別館, 可能)" in c.jir
        ]
        assert both, "二つの付け替えを同時に行った候補が無い"

    def test_the_rule_output_comes_first(self):
        pool = typed_candidates(self.TEXT, self.JIR)
        assert pool[0].jir == self.JIR
        assert pool[0].operation == "rule"

    def test_it_is_deterministic(self):
        a = typed_candidates(self.TEXT, self.JIR)
        b = typed_candidates(self.TEXT, self.JIR)
        assert [c.jir for c in a] == [c.jir for c in b]

    def test_the_budget_is_respected(self):
        pool = typed_candidates(self.TEXT, self.JIR, max_candidates=5)
        assert len(pool) <= 5


class TestWhatMustNotBeCandidates:
    """真理値・否定・条件構造を候補にしない。ここを渡せば推論を渡している。"""

    JIR = (
        "規則 R1: もし 停電() = 真 ならば 停止(対象=送水) = 真\n"
        "事実 F1: 停電() = 偽\n"
        "質問 Q1: 停止(対象=送水) = ?"
    )
    TEXT = "停電が起きれば送水を停止する。停電は起きていない。送水は停止するか。"

    @pytest.mark.parametrize("forbidden", ["停電() = 真\n", "= 不明", "= 推定真"])
    def test_truth_values_are_never_rewritten(self, forbidden):
        pool = typed_candidates(self.TEXT, self.JIR, max_candidates=64)
        facts = [
            line
            for c in pool
            for line in c.jir.splitlines()
            if line.startswith("事実 F1")
        ]
        assert all(line.endswith("= 偽") for line in facts)

    def test_the_conditional_structure_is_never_rewritten(self):
        pool = typed_candidates(self.TEXT, self.JIR, max_candidates=64)
        for candidate in pool:
            assert candidate.jir.count("もし") == self.JIR.count("もし")
            assert candidate.jir.count("ならば") == self.JIR.count("ならば")

    def test_the_statement_kinds_are_preserved(self):
        pool = typed_candidates(self.TEXT, self.JIR, max_candidates=64)
        kinds = [
            tuple(line.split()[0] for line in c.jir.splitlines() if line.strip())
            for c in pool
        ]
        assert all(k == kinds[0] for k in kinds)


class TestEveryCandidateIsWellFormed:
    TEXT = "入場券が有効なら別館へ入館できる。"
    JIR = "規則 R1: もし 有効(主体=入場券) = 真 ならば 入館(方向=別館, 可能) = 真"

    def test_all_candidates_conform_to_the_contract(self):
        for candidate in typed_candidates(self.TEXT, self.JIR, max_candidates=64):
            assert conforms(candidate.jir), candidate.jir

    def test_an_empty_rule_output_yields_only_itself(self):
        assert len(typed_candidates(self.TEXT, "")) == 1
