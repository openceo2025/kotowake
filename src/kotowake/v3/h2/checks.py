"""Deterministic checks of one sentence's reading (H2 reader version 3).

A reading that fails a check is not used: the problem is left undecided rather
than decided from a formula that cannot be what the sentence says. The checks
are necessary conditions only; passing them does not make a reading right.

1. ``grounded``: every constant in the formula is written in the sentence, and
   every predicate's stem is (「長たらしい」 matches 「長たらしくない」).
2. ``negation parity``: the number of ¬ in the formula and the number of negating
   words in the sentence have the same parity. Negating words are 「ない」 (an
   auxiliary, or the dependent adjective in 「くない」「でない」「ということはない」)
   and the words that call a statement false (誤り, 嘘, 偽, 間違い, 異なる, ...).
   Double negations cancel on both sides (「間違いでない」 is two).
3. ``conditional``: a formula with ``->`` outside a universal statement needs a
   conditional in the sentence (もし, 仮に, なら, たら, or the conjunctive ば / と); a
   universal statement may come from a bare-noun subject (「ハンデ戦は齎し兼ねる」).
4. ``names``: every individual the sentence names with 「その／この／あの」 is in the
   formula (``text_constants``), so a sentence about 「このアルコール依存症」 cannot
   be read as a statement about some unnamed thing.
"""

from __future__ import annotations

import unicodedata
from dataclasses import replace

from ...v2.fld.formula import (Formula, FormulaAnd, FormulaAtom, FormulaImplies, FormulaNot, FormulaOr,
                               FormulaQuantifier)
from .vocab import DEMONSTRATIVES, _tag, negating, stem, text_constants


def negating_words(sentence: str) -> int:
    tokens = _tag(sentence)
    return sum(negating(tokens, i) for i in range(len(tokens)))


_CONDITIONAL_TEXT = ("仮に", "もし", "なら", "たら", "とすると", "とすれば", "としたら", "れば")


def conditional(sentence: str) -> bool:
    """A conditional is written in the sentence: もし, 仮に, なら, たら, とすると, or the conjunctive ば / と.

    Plain substrings may also match inside other words (「もしくは」); that only makes the
    check pass more often.
    """
    if any(text in sentence for text in _CONDITIONAL_TEXT):
        return True
    for token in _tag(sentence):
        feature, surface = token.feature, token.surface
        if surface in ("もし", "もしも") and feature.pos1 == "副詞":
            return True
        if feature.pos1 == "助動詞" and surface in ("なら", "ならば", "たら", "だら"):
            return True
        if feature.pos1 == "助詞" and feature.pos2 == "接続助詞" and surface in ("ば", "と", "たら"):
            return True
    return False


def _walk(formula: Formula):
    yield formula
    if isinstance(formula, FormulaNot):
        yield from _walk(formula.child)
    elif isinstance(formula, FormulaQuantifier):
        yield from _walk(formula.body)
    elif isinstance(formula, (FormulaAnd, FormulaOr, FormulaImplies)):
        yield from _walk(formula.left)
        yield from _walk(formula.right)


def _implication_outside_universal(formula: Formula) -> bool:
    if isinstance(formula, FormulaQuantifier):
        return formula.kind != "forall" and any(isinstance(f, FormulaImplies) for f in _walk(formula.body))
    if isinstance(formula, FormulaImplies):
        return True
    if isinstance(formula, FormulaNot):
        return _implication_outside_universal(formula.child)
    if isinstance(formula, (FormulaAnd, FormulaOr)):
        return _implication_outside_universal(formula.left) or _implication_outside_universal(formula.right)
    return False


def bare(term: str) -> str:
    """The name without its demonstrative: 「あの変換規則」 and 「この変換規則」 are one individual."""
    for demonstrative in DEMONSTRATIVES:
        if term.startswith(demonstrative) and len(term) > len(demonstrative):
            return term[len(demonstrative):]
    return term


def canonical(formula: Formula) -> Formula:
    """The formula with every constant written as its bare name."""
    if isinstance(formula, FormulaAtom):
        return formula if formula.is_variable else FormulaAtom(formula.predicate, bare(formula.term))
    if isinstance(formula, FormulaNot):
        return FormulaNot(canonical(formula.child))
    if isinstance(formula, FormulaQuantifier):
        return replace(formula, body=canonical(formula.body))
    return type(formula)(canonical(formula.left), canonical(formula.right))


def check_reading(sentence: str, formula: Formula) -> list[str]:
    """The checks this reading fails (empty when it passes).

    The formula parser writes names in NFKC (「ＡＥ」 becomes 「AE」), so the sentence
    and its names are compared in NFKC too.
    """
    failed = []
    text = unicodedata.normalize("NFKC", sentence)
    atoms = [f for f in _walk(formula) if isinstance(f, FormulaAtom)]
    constants = {bare(a.term) for a in atoms if not a.is_variable}
    if any(name not in text for name in constants) or any(stem(a.predicate) not in text for a in atoms):
        failed.append("grounded")
    negations = sum(isinstance(f, FormulaNot) for f in _walk(formula))
    if negations % 2 != negating_words(sentence) % 2:
        failed.append("negation parity")
    if _implication_outside_universal(formula) and not conditional(sentence):
        failed.append("conditional")
    if any(unicodedata.normalize("NFKC", name) not in constants for name in text_constants([sentence])):
        failed.append("names")
    return failed


__all__ = ["bare", "canonical", "check_reading", "conditional", "negating_words"]
