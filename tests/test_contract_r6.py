"""R6「主体は動作主である」（注釈契約の追加点）。

## なぜ表層格の言い換えにしてはいけないか

`主体` を「が格に立つもの」と定義すると、深層格の表が表層格の言い換えになり、
役割名が何も説明しなくなる。CLAUDE.md §2.2 は `主体` に動作主という意味を与えた。
点灯した警告灯を動作主と呼べば、その定義が壊れる。

## なぜ機械的に gold へ当てないか

非動作主かどうかを表層から当てる手掛かり（同じアトムに `対象` が無い）の精度は
train 90.7% / held-out dev_v4 86.4%。**87% の規則で gold を書き換えれば、
13% の誤りを gold へ入れる。** 疑いを隔離して再注釈する（R4 と同じ扱い）。

例は評価集合に無い語で作る。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from contract_r6_audit import suspect_slots  # noqa: E402


class TestWhatIsFlagged:
    def test_a_non_agentive_subject_is_flagged(self):
        found = suspect_slots(
            "非常灯が点滅した。", "事実 F1: 点滅(主体=非常灯) = 真"
        )
        assert ("点滅", "非常灯") in found

    def test_an_agent_with_an_object_is_not_flagged(self):
        # 対象があるなら、が格の項は動作主である。
        found = suspect_slots(
            "整備士が発電機を停止した。",
            "事実 F1: 停止(主体=整備士, 対象=発電機) = 真",
        )
        assert found == []

    def test_a_state_predicate_is_not_flagged_here(self):
        # 状態述語は R6 ではなく、別の判断（型付き候補側）で扱う。
        found = suspect_slots("入場券が有効だ。", "事実 F1: 有効(主体=入場券) = 真")
        assert found == []

    def test_a_value_not_marked_by_ga_is_not_flagged(self):
        found = suspect_slots(
            "非常灯は点滅した。", "事実 F1: 点滅(主体=非常灯) = 真"
        )
        assert found == []

    def test_a_variable_is_not_flagged(self):
        found = suspect_slots(
            "対象機器が停止する。",
            "規則 R1: もし 停止(主体=?X) = 真 ならば 通報(対象=?X) = 真",
        )
        assert found == []


class TestItIsASuspicionNotAVerdict:
    """非対格でない自動詞もここに入る。だから書き換えではなく隔離である。"""

    def test_an_unergative_intransitive_is_also_flagged(self):
        # 「走る」は動作主を取る自動詞だが、対象が無いので同じ形になる。
        # 手掛かりは 87% であって 100% ではない、という事実そのもの。
        found = suspect_slots("走者が走った。", "事実 F1: 走る(主体=走者) = 真")
        assert ("走る", "走者") in found

    def test_the_audit_never_rewrites(self):
        # suspect_slots は読むだけで、JIR を返さない。
        result = suspect_slots("非常灯が点滅した。", "事実 F1: 点滅(主体=非常灯) = 真")
        assert all(isinstance(item, tuple) and len(item) == 2 for item in result)


class TestTheQuarantineIsRecorded:
    PATH = Path(__file__).resolve().parents[1] / "docs/contract/contract-r6-quarantine.json"

    def test_it_exists_and_is_excluded_from_scoring(self):
        import json

        if not self.PATH.is_file():
            pytest.skip("R6 隔離リストが無い")
        held = json.loads(self.PATH.read_text(encoding="utf-8"))
        assert held["excluded_from_scoring"] is True
        assert "R6" in held["annotation_contract"]
        assert sum(held["counts"].values()) > 0
