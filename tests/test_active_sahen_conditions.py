"""正の能動サ変条件が格役割を保つことを固定する。

## 何を直したか

条件節のサ変述語を、既定では複合状態名詞へ潰していた。

```text
監視員が報告書を提出した場合  ->  監視員報告書提出()
```

誰が何を提出したのかが消える。**助詞が既に役割を言っている**のだから、
そこを捨てる理由が無い（CLAUDE.md §2.2）。

```text
->  提出(主体=監視員, 対象=報告書)
```

## 適用範囲は狭い

`[名詞句 が] [任意の他の格付き引数] [サ変名詞] する (+過去・丁寧) [条件標識]`
だけである。受身・使役・否定・可能は従来どおり複合名詞化する。

例は calibration に無い語で作る。calibration の語を書き写せば、
評価集合に合わせて規則を彫ったことになる。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.pipeline import run_jir_pipeline


class TestRolesArePreserved:
    def test_subject_and_object_survive_a_case_conditional(self):
        out = natural_to_jir("監視員が報告書を提出した場合、審査を開始する。")
        assert "提出(主体=監視員, 対象=報告書)" in out
        assert "監視員報告書提出" not in out

    def test_the_same_holds_for_ba_conditionals(self):
        out = natural_to_jir("担当者が書類を提出すれば審査を開始する。")
        assert "提出(主体=担当者, 対象=書類)" in out

    def test_a_compound_sahen_stem_is_not_truncated(self):
        # 施錠保管 を 保管 に切り詰めない。
        out = natural_to_jir("操作者が危険物を施錠保管すれば搬出を認める。")
        assert "施錠保管(主体=操作者, 対象=危険物)" in out

    def test_a_subject_only_condition_also_keeps_its_role(self):
        # 他の格は任意である。が だけの文がこの修正の中心。
        out = natural_to_jir("警告灯が点灯した場合、搬送路を停止する。")
        assert "点灯(対象=警告灯)" in out  # R6: 警告灯は点灯を引き起こしていない
        assert "警告灯点灯" not in out


class TestTheRuleAndTheFactAgree:
    """規則の条件と事実が同じ literal になり、質問が解ける。"""

    TEXT = (
        "監視員が報告書を提出した場合、審査を開始する。"
        "監視員が報告書を提出した。"
        "審査を開始するか。"
    )

    def test_condition_and_fact_are_the_same_literal(self):
        out = natural_to_jir(self.TEXT)
        assert out.count("提出(主体=監視員, 対象=報告書)") >= 2

    def test_the_question_resolves_to_true(self):
        result = run_jir_pipeline(natural_to_jir(self.TEXT))
        queries = result.logic_result.to_jsonable()["queries"]
        assert queries, "質問が立っていない"
        assert queries[0]["value"] == "真"

    def test_the_trace_records_the_rule_firing(self):
        result = run_jir_pipeline(natural_to_jir(self.TEXT))
        rendered = "\n".join(str(record.to_jsonable()) for record in result.trace)
        assert "R1" in rendered, f"規則発火が Trace に無い: {rendered[:200]}"


class TestExistingOutputsAreUnchanged:
    """この修正の対象外は、従来どおり複合名詞化する。"""

    @pytest.mark.parametrize(
        "sentence,expected",
        [
            # 相手格のみ（が が無い）
            ("検査に合格すれば出荷する。", "検査合格()"),
            # 受身
            ("補助金が交付されれば着工する。", "補助金交付()"),
            # 状態名詞
            ("人員配置済の場合は出荷する。", "人員配置済()"),
            # 可能
            ("処方が確認できれば引き渡す。", "処方確認()"),
        ],
    )
    def test_it_is_preserved(self, sentence, expected):
        assert expected in natural_to_jir(sentence)

    def test_an_occurrence_verb_is_unchanged(self):
        assert "苦情()" in natural_to_jir("苦情が入れば報告する。")

    def test_a_negated_condition_is_unchanged(self):
        # 否定はこの経路に入らない。
        out = natural_to_jir("承認済がなければ出荷できる。")
        assert "提出する" not in out
        assert "承認済" in out


class TestScopeIsNarrow:
    """受身・使役・否定が挟まれば、この経路に入らない。"""

    def test_a_passive_between_the_stem_and_the_marker_blocks_it(self):
        out = natural_to_jir("補助金が交付されれば着工する。")
        assert "交付(主体=補助金)" not in out

    def test_a_causative_blocks_it(self):
        out = natural_to_jir("責任者が担当者に報告させれば記録する。")
        assert "報告(主体=責任者" not in out

    def test_no_calibration_vocabulary_is_hardcoded(self):
        from pathlib import Path

        source = Path("src/kotowake/nlp/converter.py").read_text(encoding="utf-8")
        for word in ("工程警告灯", "出荷搬送路", "入構証", "薬品庫", "緊急警報"):
            assert word not in source, f"calibration の語 {word} が規則に埋め込まれている"
