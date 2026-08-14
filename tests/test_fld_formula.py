from kotowake.v2.fld.formula import (
    FormulaAnd,
    FormulaImplies,
    FormulaNot,
    FormulaQuantifier,
    canonical_formula,
    parse_formula,
    structural_signature,
)
from kotowake.v2.fld.adapter import split_formula_facts


def test_formula_parser_covers_core_jfld_operators():
    formula = parse_formula("({A}{a} & ¬{B}{a}) -> {C}{a}")
    assert isinstance(formula, FormulaImplies)
    assert isinstance(formula.left, FormulaAnd)
    assert isinstance(formula.left.right, FormulaNot)


def test_formula_parser_covers_universal_and_existential_quantifiers():
    universal = parse_formula("(x): {A}x -> ({B}x & ¬{C}x)")
    existential = parse_formula("(Ex): {A}x")
    assert isinstance(universal, FormulaQuantifier)
    assert universal.kind == "forall"
    assert isinstance(existential, FormulaQuantifier)
    assert existential.kind == "exists"


def test_formula_shape_hash_is_stable_across_vocabulary():
    left = parse_formula("{A}{a} -> {B}{a}")
    right = parse_formula("{P}{machine} -> {Q}{machine}")
    assert structural_signature((left,)) == structural_signature((right,))
    assert canonical_formula(left) != canonical_formula(right)


def test_fact_formula_column_is_split_per_fact():
    assert split_formula_facts("fact1: {A}{a} fact2: ¬{B}{a}") == (
        ("fact1", "{A}{a}"),
        ("fact2", "¬{B}{a}"),
    )
