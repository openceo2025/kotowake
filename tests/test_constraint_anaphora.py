"""指示詞で受け直された量の解決（P4-104A）。

宣言文は長い名前を名乗り、質問文はその主要部だけで受け直す。

```text
北棟の水位は35で、警戒値は90である。この水位は警戒値以下か。
                                    ~~~~~~
                                    「北棟の水位」を指す
```

修飾部が落ちているだけで主要部は同じであり、日本語では修飾部が「の」で付く。
だから **主要部が一致する束縛がちょうど一つ** のときは指示対象が決まる。

決まらないときは解かない。近い方を取る・先の方を取るといった当て推量をすれば、
黙って別の量を比較した質問が立つ。値が入っている分だけ、間違いが見えにくい。
解けない質問が一つ立たない方が、間違った質問が立つより良い。

## 何を消費しないか

量の宣言は、指示詞で受け直されたとしても **事実として残す**。
宣言は「これから比較する値の置き場」ではなく、それ自体が主張である。
質問が一つしか参照しないことは、主張でなくなる理由にならない。

例は評価集合に無い語で作る。評価集合の語を書き写せば、
評価に合わせて規則を彫ったことになる。
"""

from pathlib import Path

from kotowake.nlp.constraints_nl import parse_constraint_query
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.pipeline import run_jir_pipeline


class TestAUniqueAntecedentIsResolved:
    TEXT = "北棟の水位は35で、警戒値は90である。この水位は警戒値以下か。"

    def test_the_demonstrative_takes_the_modified_name(self):
        assert "以下(右=90, 左=35)" in natural_to_jir(self.TEXT)

    def test_the_garbage_predicate_is_gone(self):
        # 「警戒値以下(主体=水位)」は述語ではない。標識を名前に呑み込んでいる。
        assert "警戒値以下(" not in natural_to_jir(self.TEXT)

    def test_it_also_works_through_the_query_helper(self):
        query = parse_constraint_query(
            "この水位は警戒値以下か。", "北棟の水位は35で、警戒値は90である。"
        )
        assert query is not None
        assert query.args == {"左": "35", "右": "90"}

    def test_other_demonstratives_behave_the_same(self):
        for word in ("その", "当該"):
            out = natural_to_jir(
                f"北棟の水位は35で、警戒値は90である。{word}水位は警戒値以下か。"
            )
            assert "以下(右=90, 左=35)" in out


class TestAnAmbiguousAntecedentIsNotGuessed:
    TEXT = "南棟の水位は35で、東棟の水位は90である。この水位は90以下か。"

    def test_no_constraint_query_is_built(self):
        assert "以下(右=90, 左=35)" not in natural_to_jir(self.TEXT)
        assert "以下(右=90, 左=90)" not in natural_to_jir(self.TEXT)

    def test_the_helper_returns_nothing(self):
        assert (
            parse_constraint_query(
                "この水位は90以下か。", "南棟の水位は35で、東棟の水位は90である。"
            )
            is None
        )

    def test_the_declared_quantities_still_stand(self):
        # 質問が解けなくても、宣言された量は主張である。
        out = natural_to_jir(self.TEXT)
        assert "南棟の水位(値=35)" in out
        assert "東棟の水位(値=90)" in out


class TestAPartlyBoundComparisonIsNotBuilt:
    def test_an_unbound_operand_stops_the_query(self):
        # 「警戒値」がどこにも束縛されていない。片側だけでは比較にならない。
        assert (
            parse_constraint_query("この水位は警戒値以下か。", "北棟の水位は35である。")
            is None
        )

    def test_an_unbound_demonstrative_stops_the_query(self):
        assert (
            parse_constraint_query("この流量は警戒値以下か。", "北棟の水位は35で、警戒値は90である。")
            is None
        )


class TestOtherUsesOfTheDeclaredNames:
    """宣言された量が、比較質問以外からも参照される場合。"""

    TEXT = (
        "北棟の水位は35で、警戒値は90である。"
        "この水位は警戒値以下か。水位が警戒値を超えれば避難する。"
    )

    def test_the_comparison_is_still_resolved(self):
        assert "以下(右=90, 左=35)" in natural_to_jir(self.TEXT)

    def test_the_quantities_remain_available_to_the_other_statement(self):
        out = natural_to_jir(self.TEXT)
        assert "北棟の水位(値=35)" in out
        assert "警戒値(値=90)" in out


class TestNoDemonstrativeIsUnchanged:
    def test_a_repeated_name_reads_as_before(self):
        out = natural_to_jir("流量は48で、上限は50である。流量は上限以下か？")
        assert "事実 F1: 流量(値=48) = 真" in out
        assert "事実 F2: 上限(値=50) = 真" in out
        assert "以下(右=50, 左=48)" in out

    def test_a_date_comparison_reads_as_before(self):
        out = natural_to_jir(
            "起案日は2026年4月3日、期限は2026年4月10日である。起案日は期限以前か？"
        )
        assert "以前(右=2026年4月10日, 左=2026年4月3日)" in out

    def test_a_plain_sentence_is_untouched(self):
        # 平叙文の指示詞は形態素解析側が落とす（従来どおり）。
        # 制約の照応解決はこの経路を通らない。
        assert natural_to_jir("この担当者が報告書を提出した。") == (
            "事実 F1: 提出する(主体=担当者, 対象=報告書) = 真"
        )


class TestTheDocumentStillHolds:
    TEXT = "北棟の水位は35で、警戒値は90である。この水位は警戒値以下か。"

    def test_it_parses_and_validates(self):
        result = run_jir_pipeline(natural_to_jir(self.TEXT))
        assert result.parse_ok
        assert result.valid_ok

    def test_the_answer_is_grounded_in_the_trace(self):
        result = run_jir_pipeline(natural_to_jir(self.TEXT))
        assert result.grounded


class TestTheRuleIsGeneral:
    def test_no_evaluation_vocabulary_is_hardcoded(self):
        source = Path("src/kotowake/nlp/constraints_nl.py").read_text(encoding="utf-8")
        for word in ("検証工程", "試験0", "林地", "火寅"):
            assert word not in source, f"評価集合の語 {word} が規則に埋め込まれている"

    def test_an_unseen_head_noun_behaves_the_same(self):
        # 上のどの例とも語が重ならない名前で同じ挙動になること。
        out = natural_to_jir("三号機の回転数は120で、定格は200である。この回転数は定格以下か。")
        assert "以下(右=200, 左=120)" in out
