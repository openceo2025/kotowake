"""G3: L6 制約の自然文 → JIR 変換。

凍結セットの L6 は 50 例すべてが 0% だった。制約質問は日本語として
規則的なので、規則層で扱える範囲を回帰テストとして固定する。
"""

import pytest

from kotowake.nlp.constraints_nl import parse_constraint_query, quantity_facts
from kotowake.nlp.converter import natural_to_jir


class TestQuantityFacts:
    def test_two_numeric_bindings(self):
        assert quantity_facts("実測値は48で、上限は50である。") == [
            "実測値(値=48)",
            "上限(値=50)",
        ]

    def test_particle_is_not_part_of_the_name(self):
        # 「実測値は」を名前にしない
        for literal in quantity_facts("実測値は48で、上限は50である。"):
            assert "は(" not in literal

    def test_dates(self):
        facts = quantity_facts("申込日は2026年4月3日、締切は2026年4月10日である。")
        assert "申込日(値=2026年4月3日)" in facts
        assert "締切(値=2026年4月10日)" in facts

    def test_date_year_is_not_taken_as_a_number(self):
        # 日付の 2026 を独立の数値として拾わない
        facts = quantity_facts("申込日は2026年4月3日、締切は2026年4月10日である。")
        assert all("値=2026)" not in f for f in facts)

    def test_kanji_numeral(self):
        assert quantity_facts("契約額は一千万円である。") == ["契約額(値=10000000)"]

    def test_comma_separated(self):
        assert quantity_facts("契約額は10,000円である。") == ["契約額(値=10000)"]

    def test_no_quantities_returns_empty(self):
        assert quantity_facts("佐藤が報告書を提出した。") == []


class TestComparisonQueries:
    @pytest.mark.parametrize(
        "question,predicate",
        [
            ("実測値は上限以下か？", "以下"),
            ("到達点は目標以上か？", "以上"),
            ("騒音は規制値未満か？", "未満"),
        ],
    )
    def test_operators(self, question, predicate):
        context = "実測値は48で、上限は50である。到達点は312で、目標は300である。騒音は67で、規制値は70である。"
        result = parse_constraint_query(question, context)
        assert result is not None
        assert result.predicate == predicate

    def test_particle_before_marker(self):
        # 「限度を超過」の格助詞で右辺の抽出が壊れないこと
        result = parse_constraint_query(
            "積載は限度を超過しているか？", "積載は1250で、限度は1200である。"
        )
        assert result is not None
        assert result.predicate == "超過"
        assert result.args == {"左": "1250", "右": "1200"}

    def test_unresolvable_returns_none(self):
        # 値が文脈に無ければ推測しない
        assert parse_constraint_query("実測値は上限以下か？", "特に何もない。") is None


class TestSetAndCardinality:
    def test_membership(self):
        result = parse_constraint_query(
            "技術部は配属先に含まれるか？", "配属先は営業部と技術部と管理部である。"
        )
        assert result is not None
        assert result.predicate == "含む"
        assert result.args["集合"] == "営業部|技術部|管理部"
        assert result.args["要素"] == "技術部"

    def test_cardinality(self):
        result = parse_constraint_query(
            "委員は少なくとも3人いるか？", "委員は柏原と槙野と赤松である。"
        )
        assert result is not None
        assert result.predicate == "少なくとも"
        assert result.args["個数"] == "3"


class TestEndToEnd:
    def test_numeric_comparison_document(self):
        result = natural_to_jir("実測値は48で、上限は50である。実測値は上限以下か？")
        assert "事実 F1: 実測値(値=48) = 真" in result
        assert "事実 F2: 上限(値=50) = 真" in result
        assert "以下(右=50, 左=48) = ?" in result

    def test_date_comparison_document(self):
        result = natural_to_jir(
            "申込日は2026年4月3日、締切は2026年4月10日である。申込は締切以前か？"
        )
        assert "以前(" in result
        assert "2026年4月3日" in result

    def test_numeric_predicate_is_never_emitted(self):
        # 「50(主体=実測値)」のような数字述語は命題ではない
        result = natural_to_jir("実測値は48で、上限は50である。実測値は上限以下か？")
        for line in result.splitlines():
            if line.startswith("事実"):
                predicate = line.split(":", 1)[1].split("(", 1)[0].strip()
                assert not predicate.isdigit()

    def test_plain_sentence_is_unaffected(self):
        # 量の宣言でない文は従来どおり
        assert natural_to_jir("佐藤が報告書を提出した。") == (
            "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真"
        )


class TestOccurrenceVerbs:
    """「苦情が入る」は 入る(主体=苦情) ではなく 苦情()。"""

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("苦情が入れば調査を開始する。", "苦情()"),
            ("停電が起きれば発電機を稼働する。", "停電()"),
            ("霜が降りれば収穫を早める。", "霜()"),
        ],
    )
    def test_event_noun_becomes_the_predicate(self, text, expected):
        assert f"もし {expected} = 真" in natural_to_jir(text)


class TestPossibilityAndToSuru:
    def test_n_ga_kanou(self):
        # 「当日出荷が可能だ」-> 当日出荷(可能)。可能を述語にしない。
        result = natural_to_jir("欠品がなければ当日出荷が可能だ。")
        assert "当日出荷(可能)" in result
        assert "可能(主体=" not in result

    def test_wa_to_suru(self):
        # 「検査は合格とする」-> 合格(対象=検査)。と を共同格にしない。
        result = natural_to_jir("異常値がなければ検査は合格とする。")
        assert "合格(対象=検査)" in result
        assert "共同=" not in result
