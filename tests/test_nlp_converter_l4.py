"""G3: L4 量化アトムを事実の形に揃える。

量化アトムを質問文から組み立てると、事実と別のアトムになって
論理層で照合できない。事実がその述語をどう使っているかを基準にする。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir


def quantified_line(text: str) -> str:
    for line in natural_to_jir(text).splitlines():
        if line.startswith("量化"):
            return line
    return ""


class TestQuantifierAtomFollowsTheFacts:
    def test_role_comes_from_the_fact_not_the_question(self):
        # 「いずれかの棟が改修されたか」の 棟 を引数に残さない
        line = quantified_line(
            "東棟と西棟は対象棟である。東棟は改修された。いずれかの棟が改修されたか？"
        )
        assert line.endswith("改修する(対象=?X) = 真"), line
        assert "対象=棟" not in line

    def test_other_arguments_are_kept(self):
        # 事実の 対象=帳簿 を落とさない
        line = quantified_line(
            "柏原と槙野は監査員である。柏原は帳簿を閲覧した。誰かが帳簿を閲覧したか？"
        )
        assert "主体=?X" in line
        assert "対象=帳簿" in line

    def test_richest_fact_wins(self):
        # 省略された事実ではなく、引数の揃った事実を雛形にする
        line = quantified_line(
            "秋元と峰岸は当直者である。秋元は巡回を実施したが、峰岸は実施していない。"
            "全員が実施したか？"
        )
        assert "対象=巡回" in line, line

    @pytest.mark.parametrize(
        "marker,quantifier",
        [("誰かが", "存在"), ("全員が", "全称")],
    )
    def test_quantifier_selection(self, marker, quantifier):
        line = quantified_line(
            f"柏原と槙野は監査員である。柏原は帳簿を閲覧した。{marker}帳簿を閲覧したか？"
        )
        assert line.startswith(f"量化 Q") and quantifier in line

    def test_no_domain_means_no_quantification(self):
        # 領域の宣言が無ければ量化しない（範囲の無い量化は評価できない）
        result = natural_to_jir("柏原は帳簿を閲覧した。誰かが帳簿を閲覧したか？")
        assert "量化" not in result

    def test_domain_predicate_is_not_quantified(self):
        # 領域述語そのものを量化の対象にしない
        line = quantified_line("東棟と西棟は対象棟である。いずれかが対象棟か？")
        assert "対象棟(主体=?X)" not in line
