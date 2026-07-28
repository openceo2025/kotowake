"""標識の在庫が、確定一覧と実装で一致していることを検査する。

docs/japanese-logical-markers.md が唯一の情報源であり、
src/kotowake/nlp/markers.py はその写しである。

このテストの目的は正しさの検証ではなく、**打ち止めの構造的な担保**である。
実装に 1 語足すには一覧も更新しなければならず、一覧を更新するには
「その語は機能語か内容語か」「同じ論理機能の類を丸ごと見たか」を
一覧の冒頭に書かれた手順で通ることになる。

失敗例を見るたびに 1 語ずつ足す反応的な追加を、機械的に止めるための壁。
"""

import re
from pathlib import Path

import pytest

from kotowake.nlp import markers

DOC = Path(__file__).resolve().parents[1] / "docs" / "japanese-logical-markers.md"

# 見出しの末尾に `CONSTANT_NAME` が書かれている節を、その定数の定義とみなす。
_SECTION = re.compile(r"^#{2,4} .*`([A-Z_]+)`\s*$")
_HEADING = re.compile(r"^#{1,6} ")
_BACKTICKED = re.compile(r"`([^`]+)`")


def _parse_doc() -> dict[str, list[str]]:
    """一覧から 定数名 -> 標識のリスト を取り出す。

    表の第1列のバッククォート付きの語だけを拾う。見出しが来るたびに
    対象を切り替え、定数名の無い見出しでは収集を止める（§8 の
    「ここに書かないもの」を取り込まないため）。
    """
    found: dict[str, list[str]] = {}
    current = ""
    for raw in DOC.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if _HEADING.match(line):
            heading = _SECTION.match(line)
            current = heading.group(1) if heading else ""
            if current:
                found.setdefault(current, [])
            continue
        if not current or not line.startswith("|"):
            continue
        if set(line) <= set("|-: "):
            continue  # 区切り行
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells or cells[0] in ("標識", "定数"):
            continue
        found[current].extend(_BACKTICKED.findall(cells[0]))
    return found


DOC_INVENTORY = _parse_doc()

# 一覧に載せる定数。ここに無い定数は標識ではない（品詞集合・正規表現など）。
TRACKED = [
    "CONDITION_PARTICLES",
    "CONDITION_FORMAL_NOUNS",
    "CONDITION_FORMAL_NOUNS_VERBAL",
    "LEXICAL_CONDITION_MARKERS",
    "CONDITION_ADVERBS",
    "EXCEPTION_MARKERS",
    "EXCEPTION_SUFFIXES",
    "DEFAULT_RULE_MARKERS",
    "EXISTS_MARKERS",
    "FORALL_MARKERS",
    "NEGATIVE_FORALL_MARKERS",
    "EXHAUSTIVE_PARTICLES",
    "UNIVERSAL_VALUES",
    "UNIVERSAL_VALUE_PREFIXES",
    "CLOSURE_MARKERS",
    "CLOSURE_EXHAUSTIVE",
    "CLOSURE_NEGATIONS",
    "DEMONSTRATIVES",
    "PRIORITY_TAILS",
    "PRIORITY_HOLDERS",
    "MODALITY_POSSIBLE",
    "MODALITY_OBLIGATION",
    "MODALITY_PROHIBITION",
    "BARE_IMPOSSIBILITY",
    "CONJUNCTION_MARKERS",
    "STATE_TRAILERS",
    "FORMAL_NOUNS",
    "COORDINATION_ENDINGS",
]


class TestDocumentAndCodeAgree:
    @pytest.mark.parametrize("name", TRACKED)
    def test_inventory_matches(self, name):
        assert name in DOC_INVENTORY, (
            f"{name} が docs/japanese-logical-markers.md に無い。"
            "実装に標識を足すときは一覧を先に更新すること。"
        )
        documented = set(DOC_INVENTORY[name])
        implemented = set(getattr(markers, name))
        assert implemented == documented, (
            f"{name} が一覧と食い違っている。\n"
            f"  実装にだけある: {sorted(implemented - documented)}\n"
            f"  一覧にだけある: {sorted(documented - implemented)}"
        )

    def test_truth_endings_documented(self):
        documented = set(DOC_INVENTORY.get("TRUTH_ENDINGS", []))
        assert set(markers.TRUTH_ENDINGS) == documented

    def test_every_tracked_constant_exists(self):
        missing = [n for n in TRACKED if not hasattr(markers, n)]
        assert not missing, f"markers.py に無い定数: {missing}"


class TestImplementationUsesTheInventory:
    """converter が独自の標識表を持っていないこと。

    別名代入（`_X = markers.X`）は許すが、その場で書き直すことは許さない。
    同一オブジェクトであることを要求すれば、一覧を迂回した追加ができない。
    """

    ALIASES = {
        "_COND_PARTICLES": "CONDITION_PARTICLES",
        "_EXCEPTION_MARKERS": "EXCEPTION_MARKERS",
        "_DEFAULT_RULE_MARKERS": "DEFAULT_RULE_MARKERS",
        "_LEXICAL_CONDITION_MARKERS": "LEXICAL_CONDITION_MARKERS",
        "_EXISTS_MARKERS": "EXISTS_MARKERS",
        "_FORALL_MARKERS": "FORALL_MARKERS",
        "_NEGATIVE_FORALL_MARKERS": "NEGATIVE_FORALL_MARKERS",
        "_CLOSURE_MARKERS": "CLOSURE_MARKERS",
        "_CLOSURE_EXHAUSTIVE": "CLOSURE_EXHAUSTIVE",
        "_CLOSURE_NEGATIONS": "CLOSURE_NEGATIONS",
        "_DEMONSTRATIVES": "DEMONSTRATIVES",
        "_BARE_IMPOSSIBILITY": "BARE_IMPOSSIBILITY",
        "_STATE_TRAILERS": "STATE_TRAILERS",
        "_UNIVERSAL_VALUE_WORDS": "UNIVERSAL_VALUES",
        "_UNIVERSAL_VALUE_PREFIXES": "UNIVERSAL_VALUE_PREFIXES",
        "_CONJUNCTION_MARKERS": "CONJUNCTION_MARKERS",
        "_FORMAL_NOUNS": "FORMAL_NOUNS",
        "_COORDINATION_ENDINGS": "COORDINATION_ENDINGS",
    }

    @pytest.mark.parametrize("alias, canonical", sorted(ALIASES.items()))
    def test_alias_is_the_inventory_object(self, alias, canonical):
        from kotowake.nlp import converter

        assert getattr(converter, alias) is getattr(markers, canonical), (
            f"converter.{alias} が markers.{canonical} と別物になっている。"
            "標識は一覧を単一の情報源として参照すること。"
        )


class TestModalityInventoryIsBacked:
    """様相・真理値の在庫が、実際に演算子表で作れること。

    一覧に書いてあるのに実装が出せない、という空手形を防ぐ。
    演算子表は lemma 列で持つので語ごとの照合はしないが、
    **論理機能の集合**は一致しなければならない。
    """

    def test_declared_modalities_are_produced(self):
        from kotowake.nlp.operator_stack import _PATTERNS

        produced = {m for _p, _n, _t, m in _PATTERNS if m}
        assert produced == {"可能", "義務", "禁止"}, (
            "演算子表が出す様相と、JIR が持つ様相（可能・義務・禁止）が食い違う。"
        )

    def test_declared_truth_values_are_produced(self):
        from kotowake.nlp.operator_stack import _PATTERNS

        produced = {str(t) for _p, _n, t, _m in _PATTERNS}
        declared = set(markers.TRUTH_ENDINGS.values())
        missing = declared - produced
        assert not missing, f"一覧が挙げた真理値を演算子表が出せない: {sorted(missing)}"

    def test_no_permission_modality(self):
        # 許可は JIR の契約に無い。標識として足してはならない。
        assert not hasattr(markers, "MODALITY_PERMISSION")


class TestClosureIsDeclared:
    """打ち止めの宣言が一覧に残っていること。"""

    def test_doc_states_the_freeze(self):
        text = DOC.read_text(encoding="utf-8")
        assert "打ち止め" in text
        assert "内容語" in text

    def test_no_content_word_synonyms_leaked_in(self):
        # 述語の同義は一語たりとも標識表に入れない。
        # 実際に混入した語（尽きる→在庫切れ 等）を名指しで禁止する。
        forbidden = {"在庫切れ", "寄付集約", "許認可取得", "主任就任", "騒音超過"}
        for name in TRACKED:
            words = set(getattr(markers, name))
            assert not (words & forbidden), (
                f"{name} に内容語が混入している: {sorted(words & forbidden)}"
            )
