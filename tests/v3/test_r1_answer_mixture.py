from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
import itertools
import math

import pytest

from kotowake.v3.core import (
    Atom, Binding, ConstantRef, EvidenceState, EvidenceVar, FactorGraph,
    FactorId, FactorMode, FactorOrigin, PredicateId, PredicateSignature,
    RoleId, RoleSpec, SortId, SourceId, SymbolId, TableFactor, TruthQuery,
    ValueQuery, ValueVar, VarId,
)
from kotowake.v3.connection import (
    AnswerBatch, CandidateStatus, Interpretation, Route, evaluate_batch,
)


VALUES = (SymbolId("value.a"), SymbolId("value.b"))
SORT = SortId("sort.name")


def table(label, scope, logs):
    return TableFactor(
        FactorId(label), scope, tuple(float(x) for x in logs),
        FactorOrigin(SourceId("source." + label), FactorMode.DEDUCTIVE, "group." + label),
    )


def candidate(label="c", logs=(0.0, -math.inf), weight=Fraction(1), domain=VALUES):
    variable = ValueVar(VarId(label), SORT, domain)
    graph = FactorGraph((variable,), (table(label, (variable.id,), logs),))
    return Interpretation(label, graph, ValueQuery(variable), weight)


def batch(*items, complete=True):
    return AnswerBatch("question", items, complete)


def run(*items, complete=True, per=1000, total=10000):
    return evaluate_batch(batch(*items, complete=complete), max_assignments=per, max_total_assignments=total)


def masses(result):
    return dict(zip(result.domain, result.masses))


def evidence_candidate(state):
    role = RoleId("r")
    atom = Atom(
        PredicateSignature(PredicateId("p"), (RoleSpec(role, SortId("entity")),)),
        (Binding(role, ConstantRef(SymbolId("e"), SortId("entity"))),),
    )
    var = EvidenceVar(VarId("v"), atom)
    factors = () if state is None else (
        table("observed", (var.id,), tuple(0.0 if x is state else -math.inf for x in var.domain)),
    )
    return Interpretation("evidence", FactorGraph((var,), factors), TruthQuery(atom), Fraction(1))


def test_name_propagates_through_equality_and_preserves_trace():
    x = ValueVar(VarId("x"), SORT, VALUES)
    y = ValueVar(VarId("y"), SORT, VALUES)
    graph = FactorGraph((x, y), (
        table("known", (x.id,), (0.0, -math.inf)),
        table("equal", (x.id, y.id), (0.0, -math.inf, -math.inf, 0.0)),
    ))
    result = run(Interpretation("propagation", graph, ValueQuery(y), Fraction(1)))
    assert result.route is Route.ANSWER
    assert result.answer == VALUES[0]
    assert result.masses == (1.0, 0.0)
    assert result.unresolved_mass == 0
    trace = result.candidates[0].inference.trace
    assert {x.factor_id for x in trace.factor_uses} == {f.id for f in graph.factors}
    assert result.candidates[0].factor_uses == trace.factor_uses


def test_different_referents_same_answer_do_not_require_clarification():
    result = run(candidate("dog1", weight=Fraction(1, 2)), candidate("dog2", weight=Fraction(1, 2)))
    assert result.route is Route.ANSWER
    assert result.answer == VALUES[0]
    assert result.masses == (1.0, 0.0)


def test_different_answers_and_explicit_selection():
    a = candidate("dog1", weight=Fraction(1, 2))
    b = candidate("dog2", (-math.inf, 0.0), Fraction(1, 2))
    result = run(a, b)
    assert result.route is Route.CLARIFY
    assert result.answer is None
    assert result.masses == (0.5, 0.5)
    assert {x.candidate_id: x.support for x in result.candidates} == {"dog1": (VALUES[0],), "dog2": (VALUES[1],)}
    selected = run(replace(b, weight=Fraction(1)))
    assert selected.route is Route.ANSWER
    assert selected.answer == VALUES[1]


@pytest.mark.parametrize("state,route", [
    (EvidenceState.N, Route.UNKNOWN), (EvidenceState.B, Route.CONTRADICTION),
    (EvidenceState.T, Route.ANSWER), (EvidenceState.F, Route.ANSWER),
    (None, Route.CLARIFY),
])
def test_evidence_states_are_not_value_unsatisfiability(state, route):
    result = run(evidence_candidate(state))
    assert result.route is route
    assert result.sort is None
    assert result.domain == tuple(EvidenceState)
    assert result.answer is (state if route is Route.ANSWER else None)
    if state is None:
        assert result.masses == (0.25,) * 4
    else:
        assert masses(result)[state] == 1.0


def test_failed_candidate_is_not_silently_removed_or_renormalized():
    a = candidate("good", weight=Fraction(1, 2))
    b = candidate("bad", (-math.inf, -math.inf), Fraction(1, 2))
    result = run(a, b)
    assert result.route is Route.INCOMPLETE
    assert result.answer is None
    assert result.masses == (0.5, 0.0)
    assert result.unresolved_mass == Fraction(1, 2)
    failed = next(x for x in result.candidates if x.candidate_id == "bad")
    assert failed.status is CandidateStatus.INCONSISTENT
    assert failed.inference is None
    assert failed.factor_uses[0].origin.source_id == SourceId("source.bad")
    assert failed.reason


def test_all_inconsistent_is_distinct_from_incomplete_search():
    c = candidate(logs=(-math.inf, -math.inf))
    assert run(c).route is Route.INCONSISTENT
    assert run(c, complete=False).route is Route.INCOMPLETE


@pytest.mark.parametrize("weight,missing", [(Fraction(1, 2), Fraction(1, 2)), (Fraction(1), Fraction(0))])
def test_incomplete_search_never_answers_even_with_singleton_support(weight, missing):
    result = run(candidate(weight=weight), complete=False)
    assert result.route is Route.INCOMPLETE
    assert result.answer is None
    assert result.omitted_mass == result.unresolved_mass == missing
    assert result.masses == (float(weight), 0.0)


def test_candidate_limit_keeps_successful_mass():
    a = candidate("small", weight=Fraction(1, 2))
    b = candidate("large", weight=Fraction(1, 2))
    extra = ValueVar(VarId("extra"), SORT, VALUES)
    b = replace(b, graph=FactorGraph(b.graph.variables + (extra,), b.graph.factors))
    result = run(a, b, per=2)
    assert result.route is Route.INCOMPLETE
    assert result.masses == (0.5, 0.0)
    assert result.unresolved_mass == Fraction(1, 2)
    assert next(x for x in result.candidates if x.candidate_id == "large").status is CandidateStatus.LIMIT


def test_total_budget_preflight_makes_no_solver_calls(monkeypatch):
    import kotowake.v3.connection.mixture as module
    monkeypatch.setattr(module, "infer_exact", lambda *a, **kw: pytest.fail("solver ran"))
    result = run(candidate(), total=1)
    assert result.route is Route.INCOMPLETE
    assert result.unresolved_mass == 1
    assert result.masses == (0.0, 0.0)
    assert result.candidates[0].status is CandidateStatus.LIMIT


def test_budget_exact_boundary_is_allowed():
    assert run(candidate(), per=2, total=2).route is Route.ANSWER


def test_unknown_query_has_failure_record():
    c = candidate()
    c = replace(c, query=ValueQuery(replace(c.query.variable, id=VarId("not.registered"))))
    result = run(c)
    assert result.route is Route.INCOMPLETE
    assert result.candidates[0].status is CandidateStatus.INVALID_QUERY
    assert result.unresolved_mass == 1


def test_domain_order_and_query_ids_do_not_change_answer_alignment():
    a = candidate("a", weight=Fraction(1, 2))
    b = candidate("z", (-math.inf, 0.0), Fraction(1, 2), tuple(reversed(VALUES)))
    result = run(b, a)
    assert result.route is Route.ANSWER
    assert result.masses == (1.0, 0.0)
    assert result == run(a, b)


def test_partition_scale_and_irrelevant_variable_are_not_candidate_prior():
    a = candidate("a", weight=Fraction(1, 2))
    b = candidate("b", (-math.inf, 0.0), Fraction(1, 2))
    extra = ValueVar(VarId("unrelated"), SORT, (SymbolId("u"), SymbolId("v"), SymbolId("w")))
    scaled = replace(b, graph=FactorGraph(b.graph.variables + (extra,), (
        replace(b.graph.factors[0], log_potential=(-math.inf, 100.0)),
    )))
    assert run(a, scaled).masses == run(a, b).masses == (0.5, 0.5)


def test_role_bound_answer_id_renaming_preserves_mass_up_to_mapping():
    c = candidate(logs=(math.log(3), 0.0))
    domain = (SymbolId("renamed.z"), SymbolId("renamed.a"))
    renamed = candidate("changed", logs=(math.log(3), 0.0), domain=domain)
    original = run(c)
    changed = run(renamed)
    assert original.route is changed.route
    assert masses(changed)[domain[0]] == pytest.approx(masses(original)[VALUES[0]], abs=1e-12)


@pytest.mark.parametrize("left,right", tuple(itertools.product(((1, 2, 3, 4), (4, 1, 1, 2), (0, 2, 1, 0)), repeat=2)))
def test_against_independent_direct_weight_summation(left, right):
    # Independent reference: two rows per answer value, no M1 or mixture helper.
    expected = tuple(
        float(Fraction(1, 3) * Fraction(sum(left[2*j:2*j+2]), sum(left))
              + Fraction(2, 3) * Fraction(sum(right[2*j:2*j+2]), sum(right)))
        for j in range(2)
    )
    items = []
    for index, (raw, weight) in enumerate(((left, Fraction(1, 3)), (right, Fraction(2, 3)))):
        q = ValueVar(VarId(f"q{index}"), SORT, VALUES)
        nuisance = ValueVar(VarId(f"z{index}"), SORT, VALUES)
        logs = tuple(math.log(x) if x else -math.inf for x in raw)
        graph = FactorGraph((q, nuisance), (table(f"f{index}", (q.id, nuisance.id), logs),))
        items.append(Interpretation(str(index), graph, ValueQuery(q), weight))
    result = run(*items)
    assert result.masses == pytest.approx(expected, abs=1e-12)
    assert result.route is Route.CLARIFY


def test_underflow_does_not_turn_possible_answer_into_certainty():
    result = run(candidate(logs=(0.0, -1000.0)))
    assert result.route is Route.INCOMPLETE
    assert result.answer is None
    assert result.unresolved_mass == 1
    assert result.candidates[0].status is CandidateStatus.NUMERICAL_FAILURE


def test_weighted_contribution_underflow_is_unresolved():
    tiny = Fraction(1, 10**320)
    result = run(candidate("small", (0.0, -100.0), tiny), candidate("large", weight=1-tiny))
    assert result.route is Route.INCOMPLETE
    assert result.unresolved_mass == tiny
    assert next(x for x in result.candidates if x.candidate_id == "small").status is CandidateStatus.NUMERICAL_FAILURE


@pytest.mark.parametrize("weight", [0, 0.5, True, Fraction(0), Fraction(-1), Fraction(2), Fraction(1, 10**400)])
def test_invalid_weights_are_rejected(weight):
    with pytest.raises((TypeError, ValueError)):
        candidate(weight=weight)


@pytest.mark.parametrize("id_value", ["", " leading", "trailing ", 2, None])
def test_invalid_ids_are_rejected(id_value):
    with pytest.raises((TypeError, ValueError)):
        replace(candidate(), candidate_id=id_value)


def test_invalid_batch_shapes_and_totals():
    c = candidate()
    for candidates, complete in (([], True), ((), True), ((c, c), True), ((c,), 1), ((c, candidate("d")), False)):
        with pytest.raises((TypeError, ValueError)):
            AnswerBatch("q", candidates, complete)
    with pytest.raises(ValueError):
        batch(candidate(weight=Fraction(1, 2)))
    with pytest.raises(TypeError):
        replace(c, graph="not a graph")
    with pytest.raises(TypeError):
        replace(c, query="not a query")


def test_same_spelling_different_sort_and_different_domains_are_rejected():
    a = candidate("a", weight=Fraction(1, 2))
    b = candidate("b", weight=Fraction(1, 2))
    for variable in (
        replace(b.query.variable, sort=SortId("sort.entity")),
        replace(b.query.variable, domain=(VALUES[0], SymbolId("other"))),
    ):
        with pytest.raises((TypeError, ValueError)):
            run(a, replace(b, query=ValueQuery(variable)))
    with pytest.raises((TypeError, ValueError)):
        run(a, replace(evidence_candidate(EvidenceState.T), weight=Fraction(1, 2)))


@pytest.mark.parametrize("limit", [True, 0, -1, 2.5])
def test_invalid_limits(limit):
    with pytest.raises((TypeError, ValueError)):
        run(candidate(), per=limit)
    with pytest.raises((TypeError, ValueError)):
        run(candidate(), total=limit)


def test_result_and_input_are_immutable():
    c = candidate()
    with pytest.raises(FrozenInstanceError):
        c.weight = Fraction(1, 2)
    result = run(c)
    with pytest.raises(FrozenInstanceError):
        result.answer = None


def test_unexpected_errors_are_not_hidden(monkeypatch):
    import kotowake.v3.connection.mixture as module
    def broken(*args, **kwargs):
        raise RuntimeError("unexpected implementation bug")
    monkeypatch.setattr(module, "infer_exact", broken)
    with pytest.raises(RuntimeError, match="implementation bug"):
        run(candidate())


def test_demo_is_labeled_and_json_preserves_failures_and_trace(capsys):
    import json
    from kotowake.v3.connection.demo import main
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["input_mode"] == "injected_factor_graphs_not_natural_language"
    assert [row["result"]["route"] for row in result["cases"]] == [
        "ANSWER", "ANSWER", "CLARIFY", "ANSWER", "INCOMPLETE", "INCOMPLETE", "UNKNOWN", "CONTRADICTION",
    ]
    for case in result["cases"]:
        assert case["result"]["candidates"]
        for item in case["result"]["candidates"]:
            assert item["factor_uses"]
            if item["status"] == "OK":
                assert item["inference"]["trace"]["factor_uses"] == item["factor_uses"]


def test_factor_order_invariance_after_equality_connection():
    x = ValueVar(VarId("x"), SORT, VALUES)
    y = ValueVar(VarId("y"), SORT, VALUES)
    factors = (table("f1", (x.id,), (0.0, -math.inf)), table("f2", (x.id, y.id), (0.0, -math.inf, -math.inf, 0.0)))
    a = Interpretation("c", FactorGraph((x, y), factors), ValueQuery(y), Fraction(1))
    b = replace(a, graph=FactorGraph((y, x), tuple(reversed(factors))))
    assert run(a) == run(b)
