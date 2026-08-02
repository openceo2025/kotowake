"""残差を canonical AST で分類する。早期終了しない。

## 二度直している

**一度目**（P4-101）は命題種別の配列を比べ、違えばそこで打ち切っていた。
併存する述語・役割の誤りを数えず、「残差は構造だけ」という誤った結論を
出した。0 件だったのではなく見ていなかった。

**二度目**（P4-102 初版）は打ち切りをやめたが、JIR 文字列を正規表現で
再解析していた。「canonical AST 監査」と書きながら AST を通していない。
正規表現は書式の揺れに弱く、`parse` が落ちる入力と落ちない入力を
区別できない。

ここでは `AstDocument` の型付きノードから断面を取る。
`content_key()` が `stmt_id` を含まないので、**ID と順序は
はじめから意味差にならない**。

## 二種類の集計

```text
排他の primary category  : 一件をちょうど一つの原因へ（優先順位つき）
独立した multi-label     : 上とは別に、全項目を全件について数える
```

前者で後者を打ち切らない。
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from ..jir.ast import AstDocument
from ..jir.parser import parse_document
from ..jir.validator import ERROR, validate


class AstUnavailable(Exception):
    """parse か validate に失敗して AST を作れない。"""


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text)).replace(" ", "")


def document_of(jir: str) -> AstDocument:
    """JIR から canonical AST を作る。失敗は独立の失敗として投げる。

    正規表現で読み直さない。**parse できないものを
    「述語が違う」と分類してはならない。** 原因が違う。
    """
    if not jir.strip():
        raise AstUnavailable("空の出力")
    try:
        parsed = parse_document(jir)
    except Exception as exc:
        raise AstUnavailable(f"parse 失敗: {type(exc).__name__}") from exc
    issues = [str(i) for i in validate(parsed) if i.level == ERROR]
    if issues:
        raise AstUnavailable(f"validate 失敗: {issues[0]}")
    return AstDocument.from_jir(parsed)


@dataclass(frozen=True)
class DocumentFacets:
    """AST から取り出した、比較可能な断面。ID と順序は含まない。"""

    kinds: Counter[str] = field(default_factory=Counter)
    predicates: Counter[str] = field(default_factory=Counter)
    # 三つは別のものである。以前は `role_pairs` 一つを「役割値」と
    # 呼んでいたが、中身は (役割名, 値) の対だった。名前が中身を
    # 説明していないと、報告を読む側が何を見ているか分からない。
    role_names: Counter[str] = field(default_factory=Counter)
    role_values: Counter[str] = field(default_factory=Counter)
    role_bindings: Counter[tuple[str, str]] = field(default_factory=Counter)
    truths: Counter[str] = field(default_factory=Counter)
    modalities: Counter[str] = field(default_factory=Counter)
    rule_conditions: Counter[tuple] = field(default_factory=Counter)
    rule_conclusions: Counter[tuple] = field(default_factory=Counter)
    priorities: Counter[tuple[str, str]] = field(default_factory=Counter)
    quantifiers: Counter[str] = field(default_factory=Counter)
    variables: Counter[str] = field(default_factory=Counter)
    domains: Counter[str] = field(default_factory=Counter)
    restrictions: Counter[tuple] = field(default_factory=Counter)
    closures: Counter[tuple] = field(default_factory=Counter)
    question_atoms: Counter[tuple] = field(default_factory=Counter)
    statements: int = 0


def _atom_key(atom) -> tuple:
    return (
        _normalize(atom.predicate),
        tuple(sorted((_normalize(r), _normalize(v)) for r, v in atom.roles)),
        atom.modality or "",
    )


def _absorb_atom(atom, facets: dict) -> None:
    facets["predicates"][_normalize(atom.predicate)] += 1
    for role, value in atom.roles:
        facets["role_names"][_normalize(role)] += 1
        facets["role_values"][_normalize(value)] += 1
        facets["role_bindings"][(_normalize(role), _normalize(value))] += 1
    if atom.modality:
        facets["modalities"][str(atom.modality)] += 1


def facets_of_document(document: AstDocument) -> DocumentFacets:
    """型付きノードから断面を取る。"""
    parts: dict[str, Counter] = {
        name: Counter()
        for name in (
            "kinds", "predicates", "role_names", "role_values", "role_bindings",
            "truths", "modalities", "rule_conditions", "rule_conclusions",
            "priorities", "quantifiers", "variables", "domains", "restrictions",
            "closures", "question_atoms",
        )
    }
    statements = 0

    for fact in document.facts:
        parts["kinds"]["事実"] += 1
        statements += 1
        _absorb_atom(fact.literal.atom, parts)
        parts["truths"][str(fact.literal.value)] += 1

    for rule in document.rules:
        parts["kinds"][rule.kind] += 1
        statements += 1
        for condition in rule.conditions:
            _absorb_atom(condition.atom, parts)
            parts["truths"][str(condition.value)] += 1
            parts["rule_conditions"][
                (_atom_key(condition.atom), str(condition.value))
            ] += 1
        _absorb_atom(rule.conclusion.atom, parts)
        parts["truths"][str(rule.conclusion.value)] += 1
        parts["rule_conclusions"][
            (_atom_key(rule.conclusion.atom), str(rule.conclusion.value))
        ] += 1

    for priority in document.priorities:
        parts["kinds"]["優先"] += 1
        statements += 1
        parts["priorities"][(priority.higher, priority.lower)] += 1

    for query in document.queries:
        parts["kinds"]["質問"] += 1
        statements += 1
        _absorb_atom(query.atom, parts)
        parts["question_atoms"][_atom_key(query.atom)] += 1

    for quantified in document.quantified_queries:
        parts["kinds"]["量化"] += 1
        statements += 1
        _absorb_atom(quantified.atom, parts)
        parts["truths"][str(quantified.expected)] += 1
        parts["quantifiers"][str(quantified.quantifier)] += 1
        parts["variables"][_normalize(quantified.variable)] += 1
        parts["domains"][_normalize(quantified.domain_predicate)] += 1
        parts["question_atoms"][_atom_key(quantified.atom)] += 1

    for focus in document.focuses:
        parts["kinds"][focus.kind] += 1
        statements += 1
        _absorb_atom(focus.literal.atom, parts)
        parts["truths"][str(focus.literal.value)] += 1
        parts["restrictions"][
            (
                _atom_key(focus.literal.atom),
                str(focus.operator),
                _normalize(focus.role),
                _normalize(focus.domain_predicate),
            )
        ] += 1

    for closure in document.closed_worlds:
        parts["kinds"]["閉世界"] += 1
        statements += 1
        _absorb_atom(closure.atom, parts)
        parts["closures"][
            (
                _atom_key(closure.atom),
                _normalize(closure.domain_predicate),
                _normalize(closure.domain_role),
            )
        ] += 1

    return DocumentFacets(statements=statements, **parts)


def facets_of(jir: str) -> DocumentFacets:
    """JIR から断面を取る。parse できなければ例外。"""
    return facets_of_document(document_of(jir))


FACET_LABELS: tuple[tuple[str, str], ...] = (
    ("命題種別ごとの件数", "kinds"),
    ("述語", "predicates"),
    ("役割名", "role_names"),
    ("役割値", "role_values"),
    ("役割の割当（名前と値の対）", "role_bindings"),
    ("真理値", "truths"),
    ("モダリティ", "modalities"),
    ("規則の条件", "rule_conditions"),
    ("規則の結論", "rule_conclusions"),
    ("優先関係", "priorities"),
    ("量化子", "quantifiers"),
    ("変数", "variables"),
    ("domain", "domains"),
    ("限定", "restrictions"),
    ("閉世界", "closures"),
    ("質問アトム", "question_atoms"),
)


def differing_facets(gold: str, predicted: str) -> list[str]:
    """食い違っている項目を**すべて**返す。早期終了しない。

    どちらかが parse できなければ、断面の比較は成立しない。
    空を返す（`primary_category` が別カテゴリで受ける）。
    """
    try:
        left = facets_of(gold)
        right = facets_of(predicted)
    except AstUnavailable:
        return []
    return [
        label
        for label, attribute in FACET_LABELS
        if getattr(left, attribute) != getattr(right, attribute)
    ]


def primary_category(gold: str, predicted: str) -> str:
    """排他の主分類。**最初に手を付けるべき原因**を一つ選ぶ。

    parse / validate の失敗は独立のカテゴリにする。
    そこを「述語の不一致」に混ぜると、直すべきものを取り違える。
    """
    if not predicted.strip():
        return "1_規則層が何も出せない"

    try:
        right = facets_of(predicted)
    except AstUnavailable as exc:
        return f"2_予測が AST にならない（{exc}）".split("（")[0] + "（parse/validate 失敗）"
    try:
        left = facets_of(gold)
    except AstUnavailable:
        return "3_gold が AST にならない（データ側の疑義）"

    if left.statements != right.statements:
        return "4_命題数の不一致"
    if left.kinds != right.kinds:
        return "5_命題種別の不一致（件数は同じ）"
    if left.predicates != right.predicates:
        return "6_述語の不一致"
    if left.role_names != right.role_names:
        return "7_役割名の不一致"
    if left.role_values != right.role_values:
        return "8_役割値の不一致"
    if left.role_bindings != right.role_bindings:
        return "9_役割の割当が違う（名前も値も揃っているが対応が違う）"
    if left.truths != right.truths or left.modalities != right.modalities:
        return "10_真理値・モダリティの不一致"
    if (
        left.rule_conditions != right.rule_conditions
        or left.rule_conclusions != right.rule_conclusions
    ):
        return "11_条件・結論の不一致"
    if (
        left.quantifiers != right.quantifiers
        or left.variables != right.variables
        or left.domains != right.domains
    ):
        return "12_量化構造の不一致"
    if left.restrictions != right.restrictions or left.closures != right.closures:
        return "13_限定・閉世界の不一致"
    if left.question_atoms != right.question_atoms:
        return "14_質問の不一致"
    if left.priorities != right.priorities:
        return "15_優先関係の不一致"
    return "16_断面では差が出ない"


def surface_presence(sentence: str, gold: str) -> str:
    """gold の役割値が入力表層に現れるかだけを言う。

    **導出可能かどうかは判定しない。** 以前ここで「文に『た』や『する』が
    あれば導出可能」と分類していたが、それは根拠になっていない。
    ほとんどの日本語文がその条件を満たすので、何も言っていないに等しい。

    言えるのは「表層にあるか」だけである。無い場合に何が起きているかは、
    候補生成器を実装して実際に作らせてから測る。
    """
    try:
        facets = facets_of(gold)
    except AstUnavailable:
        return "gold が AST にならない"

    normalized = _normalize(sentence)
    missing = [
        value for value in facets.role_values if value and value not in normalized
    ]
    if not missing:
        return "役割値がすべて表層にある"
    return "表層に無い役割値がある"
