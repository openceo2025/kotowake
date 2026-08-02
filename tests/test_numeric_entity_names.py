"""数字付き固有名を量宣言と取り違えないことを固定する。

## 何が起きていたか

`_BARE_BINDING` は助詞を挟まない「名前＋数値」を量の宣言として拾う。
「価格80、予算100」のためのものだが、「検査担当1237」も同じ形をしている。

```text
入力: 検査担当1237が設備記録1237を点検した。
誤り: 事実 F1: 検査担当(値=1237) = 真
      事実 F2: が設備記録(値=1237) = 真     ← 助詞まで述語名に入る
正解: 事実 F1: 点検する(主体=検査担当1237, 対象=設備記録1237) = 真
```

命題そのものが壊れるので、述語の差し替えでは直せない。

## どう分けたか

**数値の直後**で分ける。量の宣言はそこで句が切れる（読点・文末・
コピュラ・助数詞）。名前に付いた ID の後には格助詞か語の続きが来る。

許可リストにしてある。判断が付かないものは量として扱わない。
量を取り逃すのは制約が一つ立たないだけだが、名前を量と誤れば
命題が壊れる。

## 例は独立に作る

calibration の名詞や ID をここへ書き写さない。書き写せば、
calibration に合わせて規則を彫ったことになる。
"""

import pytest

from kotowake.nlp.constraints_nl import _collect_numeric_bindings
from kotowake.nlp.converter import natural_to_jir


class TestNumericNamesAreNotQuantities:
    """数字を含む固有名は実体名として残す。"""

    @pytest.mark.parametrize(
        "sentence,subject,obj",
        [
            ("担当者7788が装置7788を起動した。", "担当者7788", "装置7788"),
            ("作業員0042が計器0042を較正した。", "作業員0042", "計器0042"),
            ("監督者512が弁521を閉鎖した。", "監督者512", "弁521"),
        ],
    )
    def test_a_single_fact_is_produced(self, sentence, subject, obj):
        out = natural_to_jir(sentence)
        lines = [x for x in out.splitlines() if x.strip()]
        assert len(lines) == 1, f"命題が割れている: {out}"
        assert f"主体={subject}" in out
        assert f"対象={obj}" in out

    @pytest.mark.parametrize(
        "sentence",
        [
            "担当者7788が装置7788を起動した。",
            "作業員0042が計器0042を較正した。",
        ],
    )
    def test_no_spurious_value_predicate(self, sentence):
        out = natural_to_jir(sentence)
        assert "値=" not in out, f"名前の数字を量と読んでいる: {out}"

    @pytest.mark.parametrize(
        "sentence",
        [
            "担当者7788が装置7788を起動した。",
            "作業員0042が計器0042を較正した。",
        ],
    )
    def test_no_particle_absorbed_into_a_predicate(self, sentence):
        out = natural_to_jir(sentence)
        for particle in ("が", "を", "に"):
            assert f"\n事実 F2: {particle}" not in out
            assert not out.startswith(f"事実 F1: {particle}")

    def test_a_letter_digit_name_survives(self):
        out = natural_to_jir("設備B77を点検した。")
        assert "設備B77" in out
        assert "値=" not in out

    def test_full_width_digits_survive(self):
        out = natural_to_jir("担当者７７８８が装置７７８８を起動した。")
        assert "担当者７７８８" in out or "担当者7788" in out
        assert "値=" not in out

    def test_a_question_about_the_same_entity_stays_one_proposition(self):
        out = natural_to_jir(
            "担当者7788が装置7788を起動した。担当者7788は装置7788を起動したか。"
        )
        lines = [x for x in out.splitlines() if x.strip()]
        assert len(lines) == 2, f"事実と質問の 2 行であるべき: {out}"
        assert lines[0].startswith("事実")
        assert lines[1].startswith("質問")


class TestQuantityDeclarationsStillWork:
    """量の宣言を巻き添えにしない。"""

    def test_bare_quantities_separated_by_a_comma(self):
        bindings = _collect_numeric_bindings("価格80、予算100。")
        assert bindings.get("価格") == "80"
        assert bindings.get("予算") == "100"

    def test_quantities_with_a_topic_particle(self):
        bindings = _collect_numeric_bindings("実測値は48、上限は50である。")
        assert bindings.get("実測値") == "48"
        assert bindings.get("上限") == "50"

    def test_a_counter_suffix_is_still_a_quantity(self):
        bindings = _collect_numeric_bindings("在庫30個、発注50個。")
        assert bindings.get("在庫") == "30"

    def test_a_comparison_over_declared_quantities(self):
        out = natural_to_jir("見積額は120、予算額は200だ。見積額は予算額以下か？")
        assert "値=120" in out and "値=200" in out
        assert "以下" in out

    def test_dates_are_untouched(self):
        out = natural_to_jir(
            "納期は2026年8月15日、実際の完了日は2026年8月28日である。"
            "完了日は納期以前か？"
        )
        assert "2026年8月15日" in out and "2026年8月28日" in out


class TestTheBoundaryRuleIsGeneral:
    """calibration の語彙に合わせて彫っていないこと。"""

    def test_no_calibration_vocabulary_is_hardcoded(self):
        from pathlib import Path

        source = Path("src/kotowake/nlp/constraints_nl.py").read_text(encoding="utf-8")
        for word in ("検査担当", "設備記録", "冷却装置", "試料容器", "貸出票"):
            assert word not in source, f"calibration の語 {word} が規則に埋め込まれている"

    def test_an_unseen_name_shape_behaves_the_same(self):
        # 上のどの例とも語が重ならない名前で同じ挙動になること。
        out = natural_to_jir("整備士9301が発電機9301を停止した。")
        assert "主体=整備士9301" in out and "値=" not in out
