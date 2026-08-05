"""保守ゲートが順位づけに残す余地（G2 -> NN の橋）。

## 何を固定するか

保守ゲートは「規則層の出力が parse / validate / Trace-grounding を通るなら
上書きしない」。したがって NN が結果を変えうるのは**ゲートが開く件だけ**である。

```text
到達可能な純増 = ゲートが開く ∩ oracle が rule-only を超える
```

これが 0 なら、どんなモデルを訓練しても保守ゲート込みの成績は動かない。
P4-100 は calibration 全 1187 件でゲートが閉じたことに気付かず
「A と B は同等」と報告した。**同等ではなく未測定だった。**

## 載っている罠

**Trace-grounding は自己整合性であって、gold との一致ではない。**
意味の違う出力でも、自分の Trace と辻褄が合っていれば通る。
ゲートがこの信号だけを見ている限り、誤った出力の大半でゲートは閉じ、
順位づけは呼ばれない。ここを取り違えると、閉じたゲートの向こうで
モデルを比べて「差が無い」と報告することになる。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gate_headroom import gate_is_open  # noqa: E402

from kotowake.v2.pipeline import run_jir_pipeline


class TestTheGateCondition:
    SOUND = "事実 F1: 点検(主体=巡回員, 対象=消火器) = 真"

    def test_a_sound_rule_output_closes_the_gate(self):
        opened, reason = gate_is_open(self.SOUND)
        assert not opened
        assert reason == "規則出力が健全"

    def test_an_empty_rule_output_opens_the_gate(self):
        # 空の文書は parse も validate も Trace-grounding も通ってしまう。
        # それを「健全」と数えると、**何も出せなかった文書でゲートが閉じる**。
        opened, reason = gate_is_open("")
        assert opened
        assert "命題が無い" in reason

    def test_a_warning_only_output_opens_the_gate(self):
        opened, reason = gate_is_open("# 警告: 述語として成立しない: 'x'")
        assert opened
        assert "命題が無い" in reason

    def test_an_unparsable_rule_output_opens_the_gate(self):
        opened, _reason = gate_is_open("これは JIR ではない")
        assert opened


class TestTheTrapThatMakesTheGateUninformative:
    """自己整合性は正しさではない。"""

    RIGHT = "事実 F1: 点検(主体=巡回員, 対象=消火器) = 真"
    WRONG = "事実 F1: 清掃(主体=消火器, 対象=巡回員) = 真"

    def test_a_semantically_wrong_output_still_passes_grounding(self):
        # 述語も役割も違うのに、自分の Trace とは辻褄が合う。
        result = run_jir_pipeline(self.WRONG)
        assert result.parse_ok and result.valid_ok and result.grounded

    def test_and_therefore_closes_the_gate(self):
        # だからゲートは「間違っているが健全な出力」を守ってしまう。
        opened, reason = gate_is_open(self.WRONG)
        assert not opened
        assert reason == "規則出力が健全"

    def test_both_the_right_and_the_wrong_output_close_it(self):
        assert gate_is_open(self.RIGHT)[0] == gate_is_open(self.WRONG)[0] is False


class TestReportingDiscipline:
    """ゲートの開閉を数えずに A/B を比べない。"""

    def test_the_conservative_arm_counts_openings(self):
        from kotowake.v2.p4_100.arms import ConservativeArm
        from kotowake.v2.p4_100.scorers import RuleOnlyScorer

        arm = ConservativeArm(RuleOnlyScorer())
        arm.score("巡回員が消火器を点検した。", [TestTheGateCondition.SOUND, "事実 F1: 清掃() = 真"])
        assert arm.gate_closed_count == 1
        assert arm.gate_open_count == 0

        arm.score("何か", ["", "事実 F1: 清掃() = 真"])
        assert arm.gate_open_count == 1

    def test_a_closed_gate_leaves_the_rule_output_on_top(self):
        from kotowake.v2.p4_100.arms import ConservativeArm
        from kotowake.v2.p4_100.scorers import RuleOnlyScorer

        arm = ConservativeArm(RuleOnlyScorer())
        scores = arm.score(
            "巡回員が消火器を点検した。",
            [TestTheGateCondition.SOUND, "事実 F1: 清掃() = 真"],
        )
        assert scores[0] > max(scores[1:])


@pytest.mark.parametrize("jir", ["", "壊れた"])
def test_the_gate_opens_only_when_the_rule_layer_admits_failure(jir):
    assert gate_is_open(jir)[0]
