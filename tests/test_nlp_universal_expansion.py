"""領域全体を指す語の扱いを回帰テストとして固定する。

「両便とも延着した」の 両便 は個体名ではない。そのまま役割値に置くと
どの便のことか分からないアトムになり、質問の 第二便 と結びつかない。
成員は文書が宣言している領域から取る。宣言が無ければ何もしない。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestUniversalSubjectExpandsOverDomain:
    def test_ryouben_tomo(self):
        assert jir("第一便と第二便は配送便である。両便とも延着した。全便が延着したか？").splitlines() == [
            "事実 F1: 配送便(主体=第一便) = 真",
            "事実 F2: 配送便(主体=第二便) = 真",
            "事実 F3: 延着する(主体=第一便) = 真",
            "事実 F4: 延着する(主体=第二便) = 真",
            "量化 Q4: 全称 ?X in 配送便: 延着する(主体=?X) = 真",
        ]

    def test_dochira_mo_negated(self):
        result = jir("東棟と西棟は対象棟である。どちらも改修されていない。西棟は改修されたか？")
        assert "事実 F3: 改修する(対象=東棟) = 偽" in result
        assert "事実 F4: 改修する(対象=西棟) = 偽" in result

    def test_fact_ids_stay_unique(self):
        result = jir("北窯と南窯は稼働窯である。どちらも火入れしていない。南窯は火入れしたか？")
        ids = [x.split()[1].rstrip(":") for x in result.splitlines() if x.startswith("事実")]
        assert len(ids) == len(set(ids))


class TestTomoIsATopicMarker:
    def test_tomo_marks_the_subject(self):
        # UniDic は「とも」を接尾辞に分類するが、主題を立てる働きは「も」と同じ。
        # 助詞として扱わないと項が一つも取れない。
        assert jir("両便とも延着した。") == "事実 F1: 延着する(主体=両便) = 真"


class TestNoExpansionWithoutADomain:
    def test_without_a_domain_nothing_is_expanded(self):
        assert jir("両便とも延着した。") == "事実 F1: 延着する(主体=両便) = 真"

    def test_individual_names_are_untouched(self):
        assert jir("第一便と第二便は配送便である。第一便が延着した。第二便は延着したか？").splitlines() == [
            "事実 F1: 配送便(主体=第一便) = 真",
            "事実 F2: 配送便(主体=第二便) = 真",
            "事実 F3: 延着する(主体=第一便) = 真",
            "質問 Q4: 延着する(主体=第二便) = ?",
        ]
