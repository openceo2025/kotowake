from __future__ import annotations

import math

import pytest

from kotowake.v3.core.evidence import EvidenceState
from kotowake.v3.core.factors import DependentFactorGroupError, FactorGraph, FactorMode, FactorOrigin, TableFactor
from kotowake.v3.core.inference import NoConsistentAssignment, infer_exact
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


def origin(name: str, mode: FactorMode = FactorMode.DEDUCTIVE) -> FactorOrigin:
    return FactorOrigin(SourceId(f"source.{name}"), mode, f"group.{name}")


def factor(name: str, scope: tuple[VarId, ...], values: tuple[float, ...], mode: FactorMode = FactorMode.DEDUCTIVE) -> TableFactor:
    return TableFactor(FactorId(f"factor.{name}"), scope, values, origin(name, mode))


def value_var(name: str, symbols: tuple[str, ...]) -> ValueVar:
    return ValueVar(
        VarId(f"var.{name}"),
        SortId(f"sort.{name}"),
        tuple(SymbolId(f"symbol.{symbol}") for symbol in symbols),
    )


def evidence_atom(name: str) -> Atom:
    entity = SortId("sort.entity")
    role = RoleId("role.subject")
    signature = PredicateSignature(PredicateId(f"predicate.{name}"), (RoleSpec(role, entity),))
    return Atom(signature, (Binding(role, ConstantRef(SymbolId(f"entity.{name}"), entity)),))


def test_single_dog_name_fixture_and_complete_trace() -> None:
    person_name = value_var("person_name", ("haru", "mugi"))
    dog_name = value_var("dog_name", ("haru", "mugi"))
    graph = FactorGraph(
        (dog_name, person_name),
        (
            factor("same_name", (person_name.id, dog_name.id), (0.0, -math.inf, -math.inf, 0.0)),
            factor("person_name", (person_name.id,), (0.0, -math.inf), FactorMode.OBSERVATIONAL),
        ),
    )
    result = infer_exact(graph, ValueQuery(dog_name), max_assignments=4)
    haru, mugi = dog_name.domain

    assert result.posterior.probabilities == (1.0, 0.0)
    assert result.posterior.maximizers == (haru,)
    assert result.posterior.map_value == haru
    assert result.posterior.entropy == 0.0
    assert result.posterior.margin == 1.0
    assert result.trace.total_assignment_count == 4
    assert result.trace.feasible_assignment_count == 1
    assert tuple(item.factor_id for item in result.trace.factor_uses) == tuple(sorted((FactorId("factor.same_name"), FactorId("factor.person_name")), key=lambda item: item.value))
    assert result.trace.contributions[0].value == haru
    assert result.trace.contributions[0].log_unnormalized_mass == 0.0
    assert result.trace.contributions[0].normalized_probability == 1.0
    assert result.trace.contributions[0].feasible_assignment_count == 1
    assert result.trace.contributions[1].value == mugi
    assert result.trace.contributions[1].log_unnormalized_mass == -math.inf
    assert result.trace.contributions[1].normalized_probability == 0.0
    assert result.trace.contributions[1].feasible_assignment_count == 0
    assert result.trace.reasoning_modes == (FactorMode.DEDUCTIVE, FactorMode.OBSERVATIONAL)


def test_two_dog_fixture_retains_exact_ambiguity() -> None:
    dog = value_var("dog", ("dog_1", "dog_2"))
    name = value_var("name", ("haru", "mugi"))
    graph = FactorGraph(
        (dog, name),
        (
            factor("candidate", (dog.id,), (0.0, 0.0)),
            factor("name_of", (dog.id, name.id), (0.0, -math.inf, -math.inf, 0.0)),
        ),
    )
    result = infer_exact(graph, ValueQuery(name), max_assignments=4)

    assert result.posterior.probabilities == (0.5, 0.5)
    assert result.posterior.maximizers == name.domain
    assert result.posterior.map_value is None
    assert result.posterior.entropy == pytest.approx(0.6931471805599453, abs=1e-12)
    assert result.posterior.margin == 0.0
    assert result.trace.total_assignment_count == 4
    assert result.trace.feasible_assignment_count == 2


def test_contradiction_b_is_a_successful_evidence_value() -> None:
    atom = evidence_atom("out")
    evidence = EvidenceVar(VarId("var.evidence.out"), atom)
    graph = FactorGraph(
        (evidence,),
        (
            factor("negative", (evidence.id,), (-math.inf, -math.inf, 0.0, 0.0), FactorMode.OBSERVATIONAL),
            factor("positive", (evidence.id,), (-math.inf, 0.0, -math.inf, 0.0), FactorMode.OBSERVATIONAL),
        ),
    )
    result = infer_exact(graph, TruthQuery(atom), max_assignments=4)

    assert result.posterior.domain == evidence.domain
    assert result.posterior.probabilities == (0.0, 0.0, 0.0, 1.0)
    assert result.posterior.map_value is EvidenceState.B
    assert result.posterior.entropy == 0.0
    assert result.posterior.margin == 1.0
    assert result.trace.total_assignment_count == 4
    assert result.trace.feasible_assignment_count == 1


def test_hard_unsatisfiability_is_distinct_from_b() -> None:
    x = value_var("x", ("a", "b"))
    graph = FactorGraph(
        (x,),
        (
            factor("a", (x.id,), (0.0, -math.inf)),
            factor("b", (x.id,), (-math.inf, 0.0)),
        ),
    )

    with pytest.raises(NoConsistentAssignment) as unsatisfiable:
        infer_exact(graph, ValueQuery(x), max_assignments=2)

    assert unsatisfiable.value.assignment_count == 2
    assert unsatisfiable.value.considered_factor_ids == (FactorId("factor.a"), FactorId("factor.b"))


def test_log_space_underflow_resistance() -> None:
    x = value_var("x", ("a", "b"))
    tiny = 1e-100
    factors = [
        factor(f"small_{index:02d}", (x.id,), (math.log(tiny), math.log(tiny)))
        for index in range(99)
    ]
    factors.append(factor("small_99", (x.id,), (math.log(tiny), math.log(3.0 * tiny))))
    result = infer_exact(FactorGraph((x,), tuple(factors)), ValueQuery(x), max_assignments=2)

    assert result.posterior.probabilities == pytest.approx((0.25, 0.75), abs=1e-12)
    assert result.posterior.entropy == pytest.approx(0.5623351446188083, abs=1e-12)
    assert result.posterior.margin == pytest.approx(0.5, abs=1e-12)
    assert result.trace.log_partition == pytest.approx(100 * math.log(tiny) + math.log(4.0), abs=1e-12)
    assert len(result.trace.factor_uses) == 100


def test_dependence_group_rejection_and_independent_contrast() -> None:
    x = value_var("x", ("a", "b"))
    shared_origin = FactorOrigin(SourceId("source.shared"), FactorMode.PROBABILISTIC, "group.shared")
    first = TableFactor(FactorId("factor.first"), (x.id,), (math.log(0.9), math.log(0.1)), shared_origin)
    second = TableFactor(FactorId("factor.second"), (x.id,), (math.log(0.9), math.log(0.1)), shared_origin)
    with pytest.raises(DependentFactorGroupError) as repeated:
        FactorGraph((x,), (first, second))
    assert repeated.value.factor_ids == (first.id, second.id)

    independent = FactorGraph(
        (x,),
        (
            factor("first", (x.id,), (math.log(0.9), math.log(0.1)), FactorMode.PROBABILISTIC),
            factor("second", (x.id,), (math.log(0.9), math.log(0.1)), FactorMode.PROBABILISTIC),
        ),
    )
    result = infer_exact(independent, ValueQuery(x), max_assignments=2)
    assert result.posterior.probabilities == pytest.approx(
        (0.9878048780487805, 0.01219512195121951),
        abs=1e-12,
    )


def test_opaque_id_rename_is_semantically_invariant_after_inverse_mapping() -> None:
    original_person = value_var("person", ("haru", "mugi"))
    original_dog = value_var("dog", ("haru", "mugi"))
    original = FactorGraph(
        (original_person, original_dog),
        (
            factor("z_name", (original_person.id,), (0.0, -math.inf)),
            factor("a_same", (original_person.id, original_dog.id), (0.0, -math.inf, -math.inf, 0.0)),
        ),
    )
    original_result = infer_exact(original, ValueQuery(original_dog), max_assignments=4)

    renamed_person = ValueVar(VarId("var.zzz"), original_person.sort, (SymbolId("symbol.zzz"), SymbolId("symbol.aaa")))
    renamed_dog = ValueVar(VarId("var.aaa"), original_dog.sort, (SymbolId("symbol.zzz"), SymbolId("symbol.aaa")))
    renamed = FactorGraph(
        (renamed_person, renamed_dog),
        (
            TableFactor(
                FactorId("factor.aaa"),
                (renamed_person.id,),
                (0.0, -math.inf),
                FactorOrigin(SourceId("source.aaa"), FactorMode.DEDUCTIVE, "group.aaa"),
            ),
            TableFactor(
                FactorId("factor.zzz"),
                (renamed_person.id, renamed_dog.id),
                (0.0, -math.inf, -math.inf, 0.0),
                FactorOrigin(SourceId("source.zzz"), FactorMode.DEDUCTIVE, "group.zzz"),
            ),
        ),
    )
    renamed_result = infer_exact(renamed, ValueQuery(renamed_dog), max_assignments=4)

    assert renamed_result.posterior.probabilities == original_result.posterior.probabilities
    reverse_symbols = {
        SymbolId("symbol.zzz"): SymbolId("symbol.haru"),
        SymbolId("symbol.aaa"): SymbolId("symbol.mugi"),
    }
    assert tuple(reverse_symbols[value] for value in renamed_result.posterior.maximizers) == original_result.posterior.maximizers
    assert tuple(
        (
            reverse_symbols[contribution.value],
            contribution.log_unnormalized_mass,
            contribution.normalized_probability,
            contribution.feasible_assignment_count,
        )
        for contribution in renamed_result.trace.contributions
    ) == tuple(
        (
            contribution.value,
            contribution.log_unnormalized_mass,
            contribution.normalized_probability,
            contribution.feasible_assignment_count,
        )
        for contribution in original_result.trace.contributions
    )
    assert renamed_result.posterior.entropy == original_result.posterior.entropy
    assert renamed_result.posterior.margin == original_result.posterior.margin
    assert renamed_result.trace.total_assignment_count == original_result.trace.total_assignment_count
    assert renamed_result.trace.feasible_assignment_count == original_result.trace.feasible_assignment_count

    reverse_variable_ids = {
        VarId("var.zzz"): VarId("var.person"),
        VarId("var.aaa"): VarId("var.dog"),
    }
    reverse_factor_ids = {
        FactorId("factor.aaa"): FactorId("factor.z_name"),
        FactorId("factor.zzz"): FactorId("factor.a_same"),
    }
    reverse_source_ids = {
        SourceId("source.aaa"): SourceId("source.z_name"),
        SourceId("source.zzz"): SourceId("source.a_same"),
    }
    reverse_groups = {
        "group.aaa": "group.z_name",
        "group.zzz": "group.a_same",
    }
    restored_uses = tuple(
        sorted(
            (
                (
                    reverse_factor_ids[item.factor_id],
                    tuple(reverse_variable_ids[variable_id] for variable_id in item.scope),
                    reverse_source_ids[item.origin.source_id],
                    item.origin.mode,
                    reverse_groups[item.origin.dependence_group],
                )
                for item in renamed_result.trace.factor_uses
            ),
            key=lambda item: item[0].value,
        )
    )
    original_uses = tuple(
        (
            item.factor_id,
            item.scope,
            item.origin.source_id,
            item.origin.mode,
            item.origin.dependence_group,
        )
        for item in original_result.trace.factor_uses
    )
    assert restored_uses == original_uses
