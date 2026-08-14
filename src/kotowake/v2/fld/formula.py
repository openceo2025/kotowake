"""Small, dependency-free parser for the formula column used by JFLD.

JFLD publishes both Japanese surface text and a compact formal formula.  The
formal column is the custody boundary for this adapter: the surface text is
kept as input evidence, while this module parses the formula into a tiny
immutable tree that can be hashed, rendered, and lowered to KOTOWAKE JIR.

The grammar deliberately covers the operators used by the released JFLD
corpus, rather than pretending to be a general first-order logic parser::

    atom       := ``{P}{a}`` or ``{P}x``
    formula    := implication
    implication:= disjunction [``->`` implication]
    disjunction:= conjunction (``v`` conjunction)*
    conjunction:= unary (``&`` unary)*
    unary      := ``¬`` unary | quantifier | ``(`` formula ``)`` | atom
    quantifier := ``(`` name ``):`` formula

``(x):`` is treated as universal quantification and ``(Ex):`` as existential
quantification.  JFLD is synthetic and its symbols are opaque; no Japanese
linguistic interpretation is attempted here.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Iterator


class FormulaParseError(ValueError):
    """Raised when a JFLD formula cannot be parsed."""


@dataclass(frozen=True)
class Formula:
    """Base class for a parsed JFLD formula."""


@dataclass(frozen=True)
class FormulaAtom(Formula):
    predicate: str
    term: str
    is_variable: bool = False


@dataclass(frozen=True)
class FormulaNot(Formula):
    child: Formula


@dataclass(frozen=True)
class FormulaAnd(Formula):
    left: Formula
    right: Formula


@dataclass(frozen=True)
class FormulaOr(Formula):
    left: Formula
    right: Formula


@dataclass(frozen=True)
class FormulaImplies(Formula):
    left: Formula
    right: Formula


@dataclass(frozen=True)
class FormulaQuantifier(Formula):
    kind: str  # forall | exists
    variable: str
    body: Formula


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    position: int


_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+)
    |(?P<arrow>->|→)
    |(?P<not>¬|~)
    |(?P<and>&|∧)
    |(?P<or>v|∨|\|)
    |(?P<lparen>\()
    |(?P<rparen>\))
    |(?P<colon>:)
    |(?P<atom>\{[^{}]+\}(?:\{[^{}]+\}|[^\s(),:&|¬~→]+))
    |(?P<name>[^\s(),:&|¬~→]+)
    """,
    re.VERBOSE,
)


def repair_text_encoding(text: str) -> str:
    """Repair the common UTF-8-as-Latin-1 display error from old HF clients.

    This is intentionally opt-in at the formula boundary and only runs when
    tell-tale mojibake is present.  Normal Japanese text is returned unchanged.
    """

    if not any(marker in text for marker in ("Â", "Ã", "ã", "â")):
        return text
    try:
        repaired = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    return repaired


def _tokens(text: str) -> tuple[_Token, ...]:
    text = unicodedata.normalize("NFKC", repair_text_encoding(text))
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise FormulaParseError(
                f"式の {position} 文字目を解釈できません: {text[position:position + 20]!r}"
            )
        position = match.end()
        kind = match.lastgroup
        if kind == "space":
            continue
        assert kind is not None
        tokens.append(_Token(kind, match.group(kind), match.start()))
    tokens.append(_Token("eof", "", len(text)))
    return tuple(tokens)


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.tokens = _tokens(text)
        self.index = 0

    def current(self) -> _Token:
        return self.tokens[self.index]

    def take(self, kind: str | None = None) -> _Token:
        token = self.current()
        if kind is not None and token.kind != kind:
            raise FormulaParseError(
                f"{token.position} 文字目で {kind} が必要ですが {token.text!r} でした"
            )
        self.index += 1
        return token

    def parse(self) -> Formula:
        result = self.parse_implication()
        if self.current().kind != "eof":
            token = self.current()
            raise FormulaParseError(
                f"式の末尾に余分なトークンがあります: {token.text!r}"
            )
        return result

    def parse_implication(self) -> Formula:
        left = self.parse_or()
        if self.current().kind == "arrow":
            self.take()
            return FormulaImplies(left, self.parse_implication())
        return left

    def parse_or(self) -> Formula:
        result = self.parse_and()
        while self.current().kind == "or":
            self.take()
            result = FormulaOr(result, self.parse_and())
        return result

    def parse_and(self) -> Formula:
        result = self.parse_unary()
        while self.current().kind == "and":
            self.take()
            result = FormulaAnd(result, self.parse_unary())
        return result

    def parse_unary(self) -> Formula:
        if self.current().kind == "not":
            self.take()
            return FormulaNot(self.parse_unary())

        if self.current().kind == "lparen":
            if self._looks_like_quantifier():
                self.take("lparen")
                name = self.take("name").text
                self.take("rparen")
                self.take("colon")
                # The released corpus commonly writes ``(x): A -> B``
                # without wrapping the quantified body in another pair of
                # parentheses, so the body consumes the full implication.
                body = self.parse_implication()
                kind = "exists" if name.startswith("E") else "forall"
                variable = name[1:] if kind == "exists" else name
                if not variable:
                    raise FormulaParseError("量化変数が空です")
                return FormulaQuantifier(
                    kind,
                    variable,
                    _mark_variable(body, variable),
                )
            self.take("lparen")
            result = self.parse_implication()
            self.take("rparen")
            return result

        token = self.take("atom")
        predicate, term, is_variable = _split_atom(token.text)
        return FormulaAtom(predicate, term, is_variable)

    def _looks_like_quantifier(self) -> bool:
        return (
            self.tokens[self.index].kind == "lparen"
            and self.tokens[self.index + 1].kind == "name"
            and self.tokens[self.index + 2].kind == "rparen"
            and self.tokens[self.index + 3].kind == "colon"
        )


def _split_atom(text: str) -> tuple[str, str, bool]:
    if not text.startswith("{"):
        raise FormulaParseError(f"アトムが波括弧で始まっていません: {text!r}")
    end = text.find("}")
    if end <= 1:
        raise FormulaParseError(f"述語名が空です: {text!r}")
    predicate = text[1:end]
    rest = text[end + 1 :]
    if rest.startswith("{") and rest.endswith("}"):
        term = rest[1:-1]
        is_variable = False
    else:
        term = rest
        is_variable = bool(re.fullmatch(r"[a-z][A-Za-z0-9_]*", term))
    if not term:
        raise FormulaParseError(f"項が空です: {text!r}")
    return predicate, term, is_variable


def _mark_variable(formula: Formula, variable: str) -> Formula:
    if isinstance(formula, FormulaAtom):
        return FormulaAtom(
            formula.predicate,
            formula.term,
            formula.is_variable or formula.term == variable,
        )
    if isinstance(formula, FormulaNot):
        return FormulaNot(_mark_variable(formula.child, variable))
    if isinstance(formula, (FormulaAnd, FormulaOr, FormulaImplies)):
        cls = type(formula)
        return cls(
            _mark_variable(formula.left, variable),
            _mark_variable(formula.right, variable),
        )
    if isinstance(formula, FormulaQuantifier):
        # Shadowing is uncommon in JFLD, but an inner binder must win.
        if formula.variable == variable:
            return formula
        return FormulaQuantifier(
            formula.kind,
            formula.variable,
            _mark_variable(formula.body, variable),
        )
    raise TypeError(f"unknown formula node: {type(formula)!r}")


def parse_formula(text: str) -> Formula:
    """Parse one JFLD formula into an immutable tree."""

    if not str(text).strip():
        raise FormulaParseError("空の式です")
    return _Parser(str(text).strip()).parse()


def canonical_formula(formula: Formula) -> str:
    """Return a stable, parenthesized representation for hashing/comparison."""

    if isinstance(formula, FormulaAtom):
        marker = "var" if formula.is_variable else "const"
        return f"atom({formula.predicate!r},{formula.term!r},{marker})"
    if isinstance(formula, FormulaNot):
        return f"not({canonical_formula(formula.child)})"
    if isinstance(formula, FormulaAnd):
        return f"and({canonical_formula(formula.left)},{canonical_formula(formula.right)})"
    if isinstance(formula, FormulaOr):
        return f"or({canonical_formula(formula.left)},{canonical_formula(formula.right)})"
    if isinstance(formula, FormulaImplies):
        return f"implies({canonical_formula(formula.left)},{canonical_formula(formula.right)})"
    if isinstance(formula, FormulaQuantifier):
        return f"{formula.kind}({formula.variable!r},{canonical_formula(formula.body)})"
    raise TypeError(f"unknown formula node: {type(formula)!r}")


def formula_id(formula: Formula) -> str:
    digest = hashlib.sha256(canonical_formula(formula).encode("utf-8")).hexdigest()
    return f"f-{digest[:16]}"


def render_formula(formula: Formula) -> str:
    """Render a formula in a readable JFLD-like notation."""

    if isinstance(formula, FormulaAtom):
        term = formula.term if formula.is_variable else "{" + formula.term + "}"
        return "{" + formula.predicate + "}" + term
    if isinstance(formula, FormulaNot):
        return "¬" + _parenthesize(formula.child)
    if isinstance(formula, FormulaAnd):
        return f"({_render_binary(formula.left, '&', 2)} & {_render_binary(formula.right, '&', 2)})"
    if isinstance(formula, FormulaOr):
        return f"({_render_binary(formula.left, 'v', 1)} v {_render_binary(formula.right, 'v', 1)})"
    if isinstance(formula, FormulaImplies):
        return f"({_render_binary(formula.left, '->', 0)} -> {render_formula(formula.right)})"
    if isinstance(formula, FormulaQuantifier):
        prefix = "E" if formula.kind == "exists" else ""
        return f"({prefix}{formula.variable}): {render_formula(formula.body)}"
    raise TypeError(f"unknown formula node: {type(formula)!r}")


def _parenthesize(formula: Formula) -> str:
    if isinstance(formula, FormulaAtom):
        return render_formula(formula)
    return f"({render_formula(formula)})"


def _render_binary(formula: Formula, operator: str, precedence: int) -> str:
    rendered = render_formula(formula)
    child_precedence = _precedence(formula)
    if child_precedence < precedence:
        return f"({rendered})"
    return rendered


def _precedence(formula: Formula) -> int:
    if isinstance(formula, FormulaImplies):
        return 0
    if isinstance(formula, FormulaOr):
        return 1
    if isinstance(formula, FormulaAnd):
        return 2
    return 3


def iter_subformulas(formula: Formula) -> Iterator[Formula]:
    """Yield a node and all descendants once in canonical order."""

    seen: set[str] = set()

    def visit(node: Formula) -> Iterator[Formula]:
        key = canonical_formula(node)
        if key in seen:
            return
        seen.add(key)
        yield node
        if isinstance(node, FormulaNot):
            yield from visit(node.child)
        elif isinstance(node, (FormulaAnd, FormulaOr, FormulaImplies)):
            yield from visit(node.left)
            yield from visit(node.right)
        elif isinstance(node, FormulaQuantifier):
            yield from visit(node.body)

    yield from visit(formula)


def collect_constants(formulas: Iterable[Formula]) -> tuple[str, ...]:
    values: set[str] = set()
    for formula in formulas:
        for node in iter_subformulas(formula):
            if isinstance(node, FormulaAtom) and not node.is_variable:
                values.add(node.term)
    return tuple(sorted(values))


def substitute(formula: Formula, variable: str, value: str) -> Formula:
    """Substitute one bound variable with a constant."""

    if isinstance(formula, FormulaAtom):
        if formula.is_variable and formula.term == variable:
            return FormulaAtom(formula.predicate, value, False)
        return formula
    if isinstance(formula, FormulaNot):
        return FormulaNot(substitute(formula.child, variable, value))
    if isinstance(formula, (FormulaAnd, FormulaOr, FormulaImplies)):
        cls = type(formula)
        return cls(
            substitute(formula.left, variable, value),
            substitute(formula.right, variable, value),
        )
    if isinstance(formula, FormulaQuantifier):
        if formula.variable == variable:
            return formula
        return FormulaQuantifier(
            formula.kind,
            formula.variable,
            substitute(formula.body, variable, value),
        )
    raise TypeError(f"unknown formula node: {type(formula)!r}")


def structural_signature(formulas: Iterable[Formula]) -> str:
    """Hash formula shapes while renaming predicates and terms deterministically.

    This is deliberately separate from ``formula_id``.  The latter identifies
    exact content; this function identifies a semantic/template family for
    held-out split construction.  Names are sorted before renaming and
    top-level formula shapes are sorted, so statement order is not a leak.
    """

    formulas = tuple(formulas)
    atoms = tuple(
        node
        for formula in formulas
        for node in iter_subformulas(formula)
        if isinstance(node, FormulaAtom)
    )
    predicate_names = {
        name: f"P{index}"
        for index, name in enumerate(sorted({atom.predicate for atom in atoms}))
    }
    variables = sorted({atom.term for atom in atoms if atom.is_variable})
    constants = sorted({atom.term for atom in atoms if not atom.is_variable})
    term_names = {
        **{(name, True): f"V{index}" for index, name in enumerate(variables)},
        **{(name, False): f"C{index}" for index, name in enumerate(constants)},
    }

    def shape(node: Formula) -> str:
        if isinstance(node, FormulaAtom):
            key = (node.term, node.is_variable)
            return f"atom({predicate_names[node.predicate]},{term_names[key]})"
        if isinstance(node, FormulaNot):
            return f"not({shape(node.child)})"
        if isinstance(node, FormulaAnd):
            return f"and({shape(node.left)},{shape(node.right)})"
        if isinstance(node, FormulaOr):
            return f"or({shape(node.left)},{shape(node.right)})"
        if isinstance(node, FormulaImplies):
            return f"implies({shape(node.left)},{shape(node.right)})"
        if isinstance(node, FormulaQuantifier):
            # Bound variable spelling is not a semantic family feature.
            return f"{node.kind}({shape(node.body)})"
        raise TypeError(f"unknown formula node: {type(node)!r}")

    text = "||".join(sorted(shape(formula) for formula in formulas))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"family-{digest[:16]}"


__all__ = [
    "Formula",
    "FormulaAnd",
    "FormulaAtom",
    "FormulaImplies",
    "FormulaNot",
    "FormulaOr",
    "FormulaParseError",
    "FormulaQuantifier",
    "canonical_formula",
    "collect_constants",
    "formula_id",
    "iter_subformulas",
    "parse_formula",
    "render_formula",
    "repair_text_encoding",
    "structural_signature",
    "substitute",
]
