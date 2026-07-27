"""閉世界の宣言の言い回しを回帰テストとして固定する。

閉世界は明示宣言があるときだけ有効であり、推測で世界を閉じてはならない
（CLAUDE.md §2.3）。ここで増やすのは宣言の**言い方**であって、
宣言が無いのに閉じる経路ではない。

文型は docs/eval-set-phaseA-spec.md §5 L5 とその難所バリアントに準拠。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir

BASE = "太郎と花子は人だ。太郎は書類を提出した。"
TAIL = "花子は提出したか？"
CLOSURE = "閉世界 C1: 提出する(主体=?X, 対象=書類) in 人"


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestClosureDeclarations:
    @pytest.mark.parametrize(
        "declaration",
        [
            "提出はこの二人の範囲で閉じる。",   # 仕様書の必須文型
            "提出はこの二人に限られる。",
            "提出者はこの範囲で確定している。",
            "提出の記録はこれ以外にない。",
            "これ以外に提出した者はいない。",
            "提出したのはこの二人だけだ。",
        ],
    )
    def test_declaration_closes_the_predicate(self, declaration):
        assert CLOSURE in jir(BASE + declaration + TAIL)

    @pytest.mark.parametrize(
        "declaration",
        [
            "提出の記録はこれ以外にない。",
            "これ以外に提出した者はいない。",
            "提出したのはこの二人だけだ。",
        ],
    )
    def test_declaration_is_not_also_a_fact(self, declaration):
        # 宣言文そのものは命題ではない。事実にしてはならない。
        result = jir(BASE + declaration + TAIL)
        facts = [x for x in result.splitlines() if x.startswith("事実")]
        assert len(facts) == 3  # 人×2 + 提出×1


class TestNoClosureWithoutADeclaration:
    def test_plain_document_is_not_closed(self):
        assert "閉世界" not in jir(BASE + TAIL)

    def test_exhaustive_focus_on_an_individual_is_限定_not_closure(self):
        # 焦点が指示詞でなく個体なら、外延を閉じるのではなく限定である。
        result = jir(
            "柏原と槙野は監査員である。帳簿を閲覧したのは柏原だけである。槙野は閲覧したか？"
        )
        assert "限定" in result
        assert "閉世界" not in result
