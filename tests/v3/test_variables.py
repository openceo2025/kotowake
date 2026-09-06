from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from kotowake.v3.core.evidence import EvidenceState
from kotowake.v3.core.factors import FactorMode, FactorOrigin
from kotowake.v3.core.results import (
    FactorUse,
    InferenceResult,
    InferenceTrace,
    MarginalContribution,
    Posterior,
    TruthQuery,
    ValueQuery,
)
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


def make_atom() -> Atom:
    entity = SortId("sort.entity")
    subject = RoleId("role.subject")
    signature = PredicateSignature(
        PredicateId("predicate.observed"),
        (RoleSpec(subject, entity),),
    )
    return Atom(signature, (Binding(subject, ConstantRef(SymbolId("entity.one"), entity)),))


def test_value_variable_is_frozen_and_retains_declared_domain_order() -> None:
    value = ValueVar(
        VarId("var.value"),
        SortId("sort.name"),
        (SymbolId("symbol.second"), SymbolId("symbol.first")),
    )

    assert value.domain == (SymbolId("symbol.second"), SymbolId("symbol.first"))
    with pytest.raises(FrozenInstanceError):
        value.id = VarId("var.other")  # type: ignore[misc]


@pytest.mark.parametrize(
    ("domain", "exception"),
    [
        ((), ValueError),
        ((SymbolId("symbol.one"), SymbolId("symbol.one")), ValueError),
        ([SymbolId("symbol.one")], TypeError),
        (("symbol.one",), TypeError),
    ],
)
def test_value_variable_rejects_invalid_domains(domain: object, exception: type[Exception]) -> None:
    with pytest.raises(exception):
        ValueVar(VarId("var.value"), SortId("sort.name"), domain)  # type: ignore[arg-type]


def test_value_and_evidence_variables_validate_wrappers_and_evidence_domain_is_fixed() -> None:
    atom = make_atom()
    evidence = EvidenceVar(VarId("var.evidence"), atom)

    assert evidence.domain == (
        EvidenceState.N,
        EvidenceState.T,
        EvidenceState.F,
        EvidenceState.B,
    )
    with pytest.raises(TypeError):
        ValueVar(SymbolId("not.var"), SortId("sort.name"), (SymbolId("symbol.one"),))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ValueVar(VarId("var.value"), SymbolId("not.sort"), (SymbolId("symbol.one"),))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EvidenceVar(SymbolId("not.var"), atom)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EvidenceVar(VarId("var.evidence"), "not.atom")  # type: ignore[arg-type]


def test_queries_validate_exact_wrapper_types() -> None:
    value = ValueVar(VarId("var.value"), SortId("sort.name"), (SymbolId("symbol.one"),))
    atom = make_atom()

    assert ValueQuery(value).variable is value
    assert TruthQuery(atom).atom is atom
    with pytest.raises(TypeError):
        ValueQuery("not.value.variable")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TruthQuery("not.atom")  # type: ignore[arg-type]


def test_posterior_exposes_tie_entropy_and_margin_without_guessing() -> None:
    left = SymbolId("symbol.left")
    right = SymbolId("symbol.right")
    posterior = Posterior(VarId("var.answer"), (left, right), (0.5, 0.5))

    assert posterior.maximizers == (left, right)
    assert posterior.map_value is None
    assert posterior.entropy == pytest.approx(math.log(2.0), abs=1e-12)
    assert posterior.margin == 0.0


def test_singleton_posterior_has_unique_map_and_unit_margin() -> None:
    value = SymbolId("symbol.only")
    posterior = Posterior(VarId("var.answer"), (value,), (1.0,))

    assert posterior.maximizers == (value,)
    assert posterior.map_value == value
    assert posterior.entropy == 0.0
    assert posterior.margin == 1.0


@pytest.mark.parametrize(
    ("domain", "probabilities", "exception"),
    [
        ((), (), ValueError),
        ((SymbolId("symbol.one"),), (0.5, 0.5), ValueError),
        ((SymbolId("symbol.one"), SymbolId("symbol.one")), (0.5, 0.5), ValueError),
        ((SymbolId("symbol.one"), EvidenceState.N), (0.5, 0.5), TypeError),
        ((SymbolId("symbol.one"),), (1, ), TypeError),
        ((SymbolId("symbol.one"),), (-0.1,), ValueError),
        ((SymbolId("symbol.one"),), (math.nan,), ValueError),
        ((SymbolId("symbol.one"),), (math.inf,), ValueError),
        ((SymbolId("symbol.one"),), (0.9,), ValueError),
    ],
)
def test_posterior_rejects_invalid_domains_and_probabilities(
    domain: object,
    probabilities: object,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        Posterior(VarId("var.answer"), domain, probabilities)  # type: ignore[arg-type]


def test_result_objects_reject_lists_for_every_required_tuple() -> None:
    first = SymbolId("symbol.first")
    second = SymbolId("symbol.second")
    variable = ValueVar(VarId("var.answer"), SortId("sort.answer"), (first, second))
    origin = FactorOrigin(SourceId("source.one"), FactorMode.OBSERVATIONAL, "group.one")
    factor_use = FactorUse(FactorId("factor.one"), (variable.id,), origin)
    contributions = (
        MarginalContribution(first, 0.0, 1.0, 1),
        MarginalContribution(second, -math.inf, 0.0, 0),
    )
    posterior = Posterior(variable.id, variable.domain, (1.0, 0.0))

    with pytest.raises(TypeError):
        Posterior(variable.id, list(variable.domain), (1.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Posterior(variable.id, variable.domain, [1.0, 0.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FactorUse(factor_use.factor_id, [variable.id], origin)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        InferenceTrace(
            ValueQuery(variable),
            variable.id,
            posterior,
            [factor_use],  # type: ignore[arg-type]
            contributions,
            2,
            1,
            0.0,
        )
    with pytest.raises(TypeError):
        InferenceTrace(
            ValueQuery(variable),
            variable.id,
            posterior,
            (factor_use,),
            list(contributions),  # type: ignore[arg-type]
            2,
            1,
            0.0,
        )


def test_trace_validates_local_result_relationships_and_reasoning_modes() -> None:
    first = SymbolId("symbol.first")
    second = SymbolId("symbol.second")
    variable = ValueVar(VarId("var.answer"), SortId("sort.answer"), (first, second))
    posterior = Posterior(variable.id, variable.domain, (1.0, 0.0))
    origin = FactorOrigin(SourceId("source.one"), FactorMode.OBSERVATIONAL, "group.one")
    factor_use = FactorUse(FactorId("factor.one"), (variable.id,), origin)
    contributions = (
        MarginalContribution(first, 0.0, 1.0, 1),
        MarginalContribution(second, -math.inf, 0.0, 0),
    )
    trace = InferenceTrace(
        ValueQuery(variable),
        variable.id,
        posterior,
        (factor_use,),
        contributions,
        2,
        1,
        0.0,
    )

    assert trace.reasoning_modes == (FactorMode.OBSERVATIONAL,)
    assert InferenceResult(posterior, trace).trace is trace
    with pytest.raises(ValueError):
        InferenceTrace(
            ValueQuery(variable),
            VarId("var.other"),
            posterior,
            (factor_use,),
            contributions,
            2,
            1,
            0.0,
        )
    with pytest.raises(ValueError):
        InferenceTrace(
            ValueQuery(variable),
            variable.id,
            posterior,
            (factor_use,),
            (
                MarginalContribution(first, 0.0, 0.5, 1),
                MarginalContribution(second, -math.inf, 0.0, 0),
            ),
            2,
            1,
            0.0,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"value": "not.assignment", "log_unnormalized_mass": 0.0, "normalized_probability": 1.0, "feasible_assignment_count": 1},
        {"value": SymbolId("symbol.one"), "log_unnormalized_mass": math.nan, "normalized_probability": 1.0, "feasible_assignment_count": 1},
        {"value": SymbolId("symbol.one"), "log_unnormalized_mass": math.inf, "normalized_probability": 1.0, "feasible_assignment_count": 1},
        {"value": SymbolId("symbol.one"), "log_unnormalized_mass": 0.0, "normalized_probability": 1, "feasible_assignment_count": 1},
        {"value": SymbolId("symbol.one"), "log_unnormalized_mass": 0.0, "normalized_probability": 1.0, "feasible_assignment_count": True},
    ],
)
def test_marginal_contribution_rejects_invalid_local_fields(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        MarginalContribution(**kwargs)  # type: ignore[arg-type]
