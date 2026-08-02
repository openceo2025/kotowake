"""評価専用の意味キー。**既存の `content_key()` は壊さない。**

## なぜ別に作るのか

`AstDocument.content_key()` は ast-family の算出などに使われている。
そこを変えると、保存済みの family ID が動き、コーパスの同一性が壊れる。
だが評価には使えない。三つの理由がある。

```text
命題の順序に依存する    -> 「A(), B()」と「B(), A()」が別物になる
AND 条件の順序に依存する -> 「A かつ B」と「B かつ A」が別物になる
priority が規則 ID を持つ -> 内容が同じでも R1/R2 の付き方で別物になる
```

順序も ID も**書き方**であって、論理の内容ではない。

## 何を正規化するか

```text
statement ID   : 無視する
同種命題の順序 : multiset にする（重複数は保つ）
AND 条件の順序 : multiset にする（重複数は保つ）
役割の順序     : 無視する（AstAtom が既にソート済み）
priority       : 規則 ID を、その規則の内容へ解決する
```

**重複数は保つ。** 集合にすると「同じ事実を二度述べた」ことが消える。

## 版を持つ

比較の定義が変われば測った数字の意味も変わる。版を上げたときに
古い報告と混ぜないよう、キーの先頭に版を入れる。
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..jir.ast import AstAtom, AstDocument, AstLiteral

SEMANTIC_KEY_VERSION = "eval-semantic-key.v1"


def canonical_atom(atom: AstAtom) -> tuple:
    """役割の順序に依らないアトムのキー。

    `AstAtom.__post_init__` が roles をソート済みなので、
    ここでは明示的に固定するだけである。**依存を暗黙にしない。**
    """
    return (
        atom.predicate,
        tuple(sorted((role, str(value)) for role, value in atom.roles)),
        atom.modality or "",
    )


def canonical_literal(literal: AstLiteral) -> tuple:
    return (canonical_atom(literal.atom), str(literal.value), literal.mode)


def _multiset(items) -> tuple:
    """順序を捨て、重複数を保つ。"""
    return tuple(sorted(Counter(items).items()))


def _rule_key(rule) -> tuple:
    """規則のキー。**AND 条件を multiset にする。**

    「A かつ B」と「B かつ A」は同じ規則である。条件を並べた順序は
    書き方であって論理ではない。
    """
    return (
        rule.kind,
        _multiset(canonical_literal(condition) for condition in rule.conditions),
        canonical_literal(rule.conclusion),
    )


def semantic_key(document: AstDocument) -> tuple:
    """評価用の意味キー。ID・順序に依存しない。

    priority は規則 ID を持つので、**その ID が指す規則の内容へ解決する。**
    解決できない ID（存在しない規則を指している）はそのまま残す。
    黙って捨てると、壊れた優先宣言が正しいものと同じに見えてしまう。
    """
    rule_by_id = {rule.stmt_id: _rule_key(rule) for rule in document.rules}

    def resolve(stmt_id: str) -> Any:
        return rule_by_id.get(stmt_id, ("未解決", stmt_id))

    return (
        SEMANTIC_KEY_VERSION,
        _multiset(canonical_literal(fact.literal) for fact in document.facts),
        _multiset(_rule_key(rule) for rule in document.rules),
        _multiset(
            (resolve(priority.higher), resolve(priority.lower))
            for priority in document.priorities
        ),
        _multiset(canonical_atom(query.atom) for query in document.queries),
        _multiset(
            (
                quantified.quantifier,
                quantified.variable,
                quantified.domain_predicate,
                quantified.domain_role,
                canonical_atom(quantified.atom),
                str(quantified.expected),
            )
            for quantified in document.quantified_queries
        ),
        _multiset(
            (
                focus.kind,
                canonical_literal(focus.literal),
                focus.operator,
                focus.role,
                focus.domain_predicate,
            )
            for focus in document.focuses
        ),
        _multiset(
            (
                canonical_atom(closed.atom),
                closed.domain_predicate,
                closed.variable,
                closed.domain_role,
            )
            for closed in document.closed_worlds
        ),
    )


def semantic_key_of_jir(jir: str) -> tuple:
    """JIR から意味キーを作る。parse できなければ例外。"""
    return semantic_key(AstDocument.from_jir_text(jir))


def semantically_equal(left: str, right: str) -> bool:
    """二つの JIR が意味として同じかを返す。

    どちらかが parse できなければ「同じではない」とする。
    比較が成立しないことと、内容が違うことは本来別だが、
    **正しいと数えることだけは避ける。**
    """
    try:
        return semantic_key_of_jir(left) == semantic_key_of_jir(right)
    except Exception:
        return False
