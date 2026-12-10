import pytest

from kotowake.v2.fld.formula import parse_formula
from kotowake.v3.h2.solver import Unsupported, decide, explain


def run(facts, hypothesis):
    return decide([parse_formula(f) for f in facts], parse_formula(hypothesis))


@pytest.mark.parametrize("facts, hypothesis, label", [
    (["{A}{a}", "{A}{a} -> {B}{a}"], "{B}{a}", "PROVED"),
    (["{A}{a}", "{A}{a} -> {B}{a}"], "¬{B}{a}", "DISPROVED"),
    (["{A}{a}"], "{B}{a}", "UNKNOWN"),
    (["(x): {A}x -> {B}x", "{A}{b}"], "{B}{b}", "PROVED"),
    (["(x): {A}x -> ¬{B}x", "{A}{b}"], "{B}{b}", "DISPROVED"),
    (["({A}{a} v {C}{a})", "{A}{a} -> {B}{a}", "{C}{a} -> {B}{a}"], "{B}{a}", "PROVED"),
    (["¬({A}{a} & {B}{a})", "{A}{a}"], "{B}{a}", "DISPROVED"),
    (["(Ex): {A}x", "(x): {A}x -> {B}x"], "(Ex): {B}x", "PROVED"),
    (["(Ex): {A}x"], "{A}{a}", "UNKNOWN"),
    (["(x): {A}x"], "{A}{a}", "PROVED"),
    (["(x): {A}x"], "(x): {A}x", "PROVED"),
    (["{A}{a}"], "(x): {A}x", "UNKNOWN"),
    (["¬(Ex): {A}x"], "{A}{a}", "DISPROVED"),
    (["{A}{a}", "¬{A}{a}"], "{B}{b}", "CONTRADICTION"),
    (["(x): ({A}x v {B}x) -> {C}x", "{B}{a}"], "{C}{a}", "PROVED"),
    (["¬(¬{A}{a} & ¬{B}{a})", "¬{A}{a}"], "{B}{a}", "PROVED"),
])
def test_entailment_cases(facts, hypothesis, label):
    assert run(facts, hypothesis) == label


def test_explanation_is_minimal_and_sufficient():
    facts = [parse_formula(f) for f in ["{C}{c}", "{A}{a}", "{D}{d} -> {E}{d}", "{A}{a} -> {B}{a}", "{F}{f}"]]
    hypothesis = parse_formula("{B}{a}")
    assert decide(facts, hypothesis) == "PROVED"
    kept = explain(facts, hypothesis, "PROVED")
    assert kept == [1, 3]
    assert decide([facts[i] for i in kept], hypothesis) == "PROVED"
    assert explain(facts, hypothesis, "UNKNOWN") == []


def test_dependent_existential_is_rejected_not_guessed():
    with pytest.raises(Unsupported):
        run(["(x): (Ey): ({A}x -> {B}y)"], "{B}{a}")


def test_cdcl_agrees_with_plain_dpll_on_random_formulas():
    import random
    from kotowake.v3.h2.solver import _satisfiable, _satisfiable_dpll
    rng = random.Random(7)
    outcomes = set()
    for _ in range(600):
        variables = rng.randint(3, 12)
        clauses = [[rng.choice((1, -1)) * rng.randint(1, variables) for _ in range(rng.randint(1, 4))]
                   for _ in range(rng.randint(1, 4 * variables))]
        expected = _satisfiable_dpll(clauses)
        assert _satisfiable([list(c) for c in clauses]) == expected, clauses
        outcomes.add(expected)
    assert outcomes == {True, False}
