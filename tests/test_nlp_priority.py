"""自然文の優先宣言と、可能の否定を回帰テストとして固定する。

優先は規則の間にしか宣言できない。したがって「〜の規則が優先する」が
あること自体が、直前の二文が事実ではなく既定規則だった証拠である。
例外標識のときと同じ論法で、判断材料は同一文書内にしかない。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestNaturalLanguagePriority:
    def test_descriptor_resolves_to_rule_ids(self):
        assert jir(
            "有資格者は操作できる。未講習者は操作できない。未講習の規則が優先する。"
        ).splitlines() == [
            "規則 R1: もし 有資格者() = 真 ならば 操作(可能) = 真",
            "規則 R2: もし 未講習者() = 真 ならば 操作(可能) = 偽",
            "優先: R2 > R1",
        ]

    def test_priority_sentence_is_not_a_fact(self):
        # 「優先する(主体=規則)」という事実にしてはならない。
        assert "優先する(" not in jir(
            "会員は入場できる。停止処分者は入場できない。停止処分の規則が優先する。"
        )

    def test_explicit_rule_ids_still_work(self):
        assert jir("例外規則 R2 は R1 より優先する。") == "優先: R2 > R1"

    def test_no_pair_means_no_declaration(self):
        # 対になる規則が見つからなければ何も足さない。
        result = jir("有資格者は操作できる。未講習の規則が優先する。")
        assert "優先:" not in result


class TestNegatedPotential:
    """「操作できない」は可能の否定であって 出来る の否定ではない。"""

    def test_negated_potential(self):
        assert jir("未講習者は操作できない。") == "事実 F1: 操作(主体=未講習者, 可能) = 偽"

    def test_affirmative_potential_unchanged(self):
        assert jir("有資格者は操作できる。") == "事実 F1: 操作(主体=有資格者, 可能) = 真"

    def test_dangen_dekinai_is_still_unknown(self):
        # 「とは断言できない」は §4 では 不明。可能の否定に潰してはならない。
        assert jir("太郎が書類を提出するとは断言できない。").endswith("= 不明")
