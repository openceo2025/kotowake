from __future__ import annotations

import itertools
import math

import pytest

from kotowake.v3.core.evidence import EvidenceState
from kotowake.v3.core.factors import FactorGraph, FactorMode, FactorOrigin, TableFactor
from kotowake.v3.core import inference
from kotowake.v3.core.inference import (
    NoConsistentAssignment,
    NumericalInferenceError,
    StateSpaceTooLarge,
    UnknownQuery,
    infer_exact,
)
from kotowake.v3.core.results import TruthQuery, ValueQuery
from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    FactorId,
    PredicateId,
    PredicateSignature,
    RoleId,
    RoleSpec,
    SortId,
    SourceId,
    SymbolId,
    VarId,
)
from kotowake.v3.core.variables import EvidenceVar, ValueVar


ORIGINAL_PRODUCT = itertools.product


def value_var(name: str, size: int = 2) -> ValueVar:
    return ValueVar(
        VarId(f"var.{name}"),
        SortId("sort.value"),
        tuple(SymbolId(f"symbol.{name}.{index}") for index in range(size)),
    )


def origin(name: str) -> FactorOrigin:
    return FactorOrigin(SourceId(f"source.{name}"), FactorMode.PROBABILISTIC, f"group.{name}")


def factor(name: str, scope: tuple[VarId, ...], values: tuple[float, ...]) -> TableFactor:
    return TableFactor(FactorId(f"factor.{name}"), scope, values, origin(name))


def evidence_atom(name: str) -> Atom:
    entity = SortId("sort.entity")
    role = RoleId("role.subject")
    signature = PredicateSignature(PredicateId(f"predicate.{name}"), (RoleSpec(role, entity),))
    return Atom(signature, (Binding(role, ConstantRef(SymbolId(f"entity.{name}"), entity)),))


def test_no_factor_graph_has_uniform_value_marginal_and_no_guessed_map() -> None:
    x = value_var("x")
    result = infer_exact(FactorGraph((x,), ()), ValueQuery(x), max_assignments=2)

    assert result.posterior.probabilities == (0.5, 0.5)
    assert result.posterior.map_value is None
    assert result.trace.total_assignment_count == 2
    assert result.trace.feasible_assignment_count == 2
    assert result.trace.factor_uses == ()


def test_unobserved_evidence_variable_is_uniform_instead_of_implicitly_unknown() -> None:
    atom = evidence_atom("unobserved")
    evidence = EvidenceVar(VarId("var.evidence.unobserved"), atom)
    result = infer_exact(FactorGraph((evidence,), ()), TruthQuery(atom), max_assignments=4)

    assert result.posterior.domain == evidence.domain
    assert result.posterior.probabilities == (0.25, 0.25, 0.25, 0.25)
    assert result.posterior.map_value is None


def test_zero_arity_finite_factor_is_traced_and_impossible_constant_is_unsatisfiable() -> None:
    x = value_var("x")
    constant = factor("constant", (), (math.log(7.0),))
    result = infer_exact(FactorGraph((x,), (constant,)), ValueQuery(x), max_assignments=2)

    assert result.posterior.probabilities == (0.5, 0.5)
    assert result.trace.factor_uses[0].factor_id == constant.id
    impossible = factor("impossible", (), (-math.inf,))
    with pytest.raises(NoConsistentAssignment):
        infer_exact(FactorGraph((x,), (impossible,)), ValueQuery(x), max_assignments=2)


def test_row_major_lookup_uses_last_scope_variable_as_fastest_axis() -> None:
    x = value_var("x", 2)
    y = value_var("y", 3)
    cells = tuple(math.log(value) for value in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    result = infer_exact(
        FactorGraph((x, y), (factor("table", (x.id, y.id), cells),)),
        ValueQuery(y),
        max_assignments=6,
    )

    assert result.posterior.probabilities == pytest.approx((5.0 / 21.0, 7.0 / 21.0, 9.0 / 21.0), abs=1e-12)
    assert tuple(item.log_unnormalized_mass for item in result.trace.contributions) == pytest.approx(
        (math.log(5.0), math.log(7.0), math.log(9.0)),
        abs=1e-12,
    )


def test_row_major_index_maps_every_two_by_three_assignment() -> None:
    x = value_var("x", 2)
    y = value_var("y", 3)
    positions = {
        x.id: {value: index for index, value in enumerate(x.domain)},
        y.id: {value: index for index, value in enumerate(y.domain)},
    }
    expected = {
        (x.domain[0], y.domain[0]): 0,
        (x.domain[0], y.domain[1]): 1,
        (x.domain[0], y.domain[2]): 2,
        (x.domain[1], y.domain[0]): 3,
        (x.domain[1], y.domain[1]): 4,
        (x.domain[1], y.domain[2]): 5,
    }
    for values, index in expected.items():
        assignment = {x.id: values[0], y.id: values[1]}
        assert inference._factor_cell_index((x.id, y.id), positions, assignment) == index


def test_exact_solver_rejects_invalid_entry_arguments_and_unknown_value_query() -> None:
    x = value_var("x")
    graph = FactorGraph((x,), ())
    with pytest.raises(TypeError):
        infer_exact("not.graph", ValueQuery(x), max_assignments=2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        infer_exact(graph, "not.query", max_assignments=2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        infer_exact(graph, ValueQuery(x), max_assignments=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        infer_exact(graph, ValueQuery(x), max_assignments=0)
    missing = ValueVar(x.id, SortId("sort.other"), x.domain)
    with pytest.raises(UnknownQuery):
        infer_exact(graph, ValueQuery(missing), max_assignments=2)
    different_domain = ValueVar(x.id, x.sort, tuple(reversed(x.domain)))
    with pytest.raises(UnknownQuery):
        infer_exact(graph, ValueQuery(different_domain), max_assignments=2)
    with pytest.raises(UnknownQuery):
        infer_exact(graph, TruthQuery(evidence_atom("missing")), max_assignments=2)


def test_state_limit_is_checked_before_product_enumeration(monkeypatch: pytest.MonkeyPatch) -> None:
    x = value_var("x", 10)
    y = value_var("y", 10)
    z = value_var("z", 2)
    uniform = factor("uniform", (x.id, y.id, z.id), tuple(0.0 for _ in range(200)))
    graph = FactorGraph((x, y, z), (uniform,))

    def fail_product(*args: object, **kwargs: object) -> object:
        raise AssertionError("enumeration should not begin")

    monkeypatch.setattr("kotowake.v3.core.inference.itertools.product", fail_product)
    with pytest.raises(StateSpaceTooLarge) as limited:
        infer_exact(graph, ValueQuery(z), max_assignments=199)
    assert limited.value.required_assignments == 200
    assert limited.value.max_assignments == 199

    monkeypatch.setattr("kotowake.v3.core.inference.itertools.product", ORIGINAL_PRODUCT)
    result = infer_exact(graph, ValueQuery(z), max_assignments=200)
    assert result.posterior.probabilities == (0.5, 0.5)
    assert result.trace.total_assignment_count == 200


def test_factor_and_variable_input_orders_do_not_change_trace_or_posterior() -> None:
    x = value_var("x")
    y = value_var("y")
    factors = (
        factor("x", (x.id,), (math.log(0.8), math.log(0.2))),
        factor("link", (x.id, y.id), (math.log(0.9), math.log(0.1), math.log(0.1), math.log(0.9))),
        factor("y", (y.id,), (math.log(0.3), math.log(0.7))),
    )
    expected = None
    for variable_order in ((x, y), (y, x)):
        for factor_order in itertools.permutations(factors):
            result = infer_exact(FactorGraph(variable_order, factor_order), ValueQuery(y), max_assignments=4)
            assert result.posterior.probabilities == pytest.approx(
                (0.5495049504950494, 0.45049504950495045),
                abs=1e-12,
            )
            assert result.posterior.entropy == pytest.approx(0.6882376605759452, abs=1e-12)
            assert result.posterior.margin == pytest.approx(0.09900990099009899, abs=1e-12)
            current = (
                result.trace.factor_uses,
                result.trace.contributions,
                result.trace.total_assignment_count,
                result.trace.feasible_assignment_count,
                result.trace.algorithm,
            )
            if expected is None:
                expected = current
            else:
                assert current == expected


def test_finite_overflow_is_reported_instead_of_becoming_a_probability() -> None:
    x = value_var("x")
    graph = FactorGraph(
        (x,),
        (
            factor("huge_a", (x.id,), (1e308, 1e308)),
            factor("huge_b", (x.id,), (1e308, 1e308)),
        ),
    )

    with pytest.raises(NumericalInferenceError):
        infer_exact(graph, ValueQuery(x), max_assignments=2)
