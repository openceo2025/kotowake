from __future__ import annotations

import math

import pytest

from kotowake.v3.core.evidence import EvidenceState
from kotowake.v3.core.factors import (
    DependentFactorGroupError,
    DuplicateEvidenceAtom,
    DuplicateFactorId,
    DuplicateVariableId,
    FactorGraph,
    FactorOrigin,
    FactorShapeMismatch,
    FactorMode,
    TableFactor,
    UnknownVariable,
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


def origin(name: str) -> FactorOrigin:
    return FactorOrigin(SourceId(f"source.{name}"), FactorMode.OBSERVATIONAL, f"group.{name}")


def value_var(name: str, size: int = 2) -> ValueVar:
    return ValueVar(
        VarId(f"var.{name}"),
        SortId("sort.value"),
        tuple(SymbolId(f"symbol.{name}.{index}") for index in range(size)),
    )


def atom(name: str) -> Atom:
    entity = SortId("sort.entity")
    role = RoleId("role.subject")
    signature = PredicateSignature(PredicateId(f"predicate.{name}"), (RoleSpec(role, entity),))
    return Atom(signature, (Binding(role, ConstantRef(SymbolId(f"entity.{name}"), entity)),))


def factor(name: str, scope: tuple[VarId, ...], cells: tuple[float, ...]) -> TableFactor:
    return TableFactor(FactorId(f"factor.{name}"), scope, cells, origin(name))


def test_table_factor_rejects_invalid_local_structure_and_cells() -> None:
    variable = VarId("var.one")
    valid_origin = origin("one")
    with pytest.raises(TypeError):
        TableFactor(SymbolId("not.factor"), (variable,), (0.0,), valid_origin)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TableFactor(FactorId("factor.one"), [variable], (0.0,), valid_origin)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TableFactor(FactorId("factor.one"), (variable,), [0.0], valid_origin)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TableFactor(FactorId("factor.one"), (SymbolId("not.var"),), (0.0,), valid_origin)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TableFactor(FactorId("factor.one"), (variable, variable), (0.0,), valid_origin)
    with pytest.raises(ValueError):
        TableFactor(FactorId("factor.one"), (variable,), (), valid_origin)
    for bad in (1, True, math.nan, math.inf):
        expected = TypeError if type(bad) is not float else ValueError
        with pytest.raises(expected):
            TableFactor(FactorId("factor.one"), (variable,), (bad,), valid_origin)  # type: ignore[arg-type]

    accepted = TableFactor(FactorId("factor.valid"), (), (-math.inf,), valid_origin)
    assert accepted.log_potential == (-math.inf,)


def test_graph_canonicalizes_registry_and_factors_without_reordering_domains_or_scopes() -> None:
    x = value_var("x", 2)
    y = value_var("y", 3)
    second = factor("z", (y.id, x.id), tuple(float(index) for index in range(6)))
    first = factor("a", (x.id,), (0.0, 1.0))

    graph = FactorGraph((y, x), (second, first))

    assert tuple(variable.id for variable in graph.variables) == (x.id, y.id)
    assert tuple(item.id for item in graph.factors) == (first.id, second.id)
    assert graph.factors[1].scope == (y.id, x.id)
    assert graph.factors[1].log_potential == tuple(float(index) for index in range(6))


def test_graph_rejects_duplicate_ids_atoms_unregistered_scope_and_shape() -> None:
    x = value_var("x")
    y = value_var("y")
    with pytest.raises(DuplicateVariableId) as duplicate_variable:
        FactorGraph((x, ValueVar(x.id, SortId("sort.other"), y.domain)), ())
    assert duplicate_variable.value.variable_id == x.id

    first_atom = atom("same")
    evidence_a = EvidenceVar(VarId("var.evidence.a"), first_atom)
    evidence_b = EvidenceVar(VarId("var.evidence.b"), first_atom)
    with pytest.raises(DuplicateEvidenceAtom) as duplicate_atom:
        FactorGraph((evidence_b, evidence_a), ())
    assert duplicate_atom.value.atom == first_atom
    assert duplicate_atom.value.variable_ids == (evidence_a.id, evidence_b.id)

    first = factor("one", (x.id,), (0.0, 0.0))
    duplicate = TableFactor(first.id, (y.id,), (0.0, 0.0), origin("two"))
    with pytest.raises(DuplicateFactorId) as duplicate_factor:
        FactorGraph((x, y), (duplicate, first))
    assert duplicate_factor.value.factor_id == first.id

    unknown = factor("unknown", (VarId("var.missing"),), (0.0, 0.0))
    with pytest.raises(UnknownVariable) as missing:
        FactorGraph((x,), (unknown,))
    assert missing.value.variable_id == VarId("var.missing")
    assert missing.value.factor_id == unknown.id

    wrong_shape = factor("shape", (x.id,), (0.0,))
    with pytest.raises(FactorShapeMismatch) as shape:
        FactorGraph((x,), (wrong_shape,))
    assert shape.value.factor_id == wrong_shape.id
    assert shape.value.expected_cells == 2
    assert shape.value.actual_cells == 1

    too_many = factor("too_many", (x.id,), (0.0, 0.0, 0.0))
    with pytest.raises(FactorShapeMismatch) as oversized:
        FactorGraph((x,), (too_many,))
    assert oversized.value.expected_cells == 2
    assert oversized.value.actual_cells == 3


def test_graph_rejects_all_repeated_dependence_group_members_before_inference() -> None:
    x = value_var("x")
    first = TableFactor(FactorId("factor.z"), (x.id,), (0.0, 0.0), FactorOrigin(SourceId("source.z"), FactorMode.DEDUCTIVE, "group.shared"))
    second = TableFactor(FactorId("factor.a"), (x.id,), (0.0, 0.0), FactorOrigin(SourceId("source.a"), FactorMode.DEDUCTIVE, "group.shared"))
    third = TableFactor(FactorId("factor.m"), (x.id,), (0.0, 0.0), FactorOrigin(SourceId("source.m"), FactorMode.DEDUCTIVE, "group.shared"))

    with pytest.raises(DependentFactorGroupError) as repeated:
        FactorGraph((x,), (first, second, third))

    assert repeated.value.dependence_group == "group.shared"
    assert repeated.value.factor_ids == (second.id, third.id, first.id)


def test_graph_rejects_wrong_member_wrappers_and_zero_arity_shape() -> None:
    x = value_var("x")
    with pytest.raises(TypeError):
        FactorGraph([x], ())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FactorGraph((x,), [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FactorGraph((x,), ("not.factor",))  # type: ignore[arg-type]
    with pytest.raises(FactorShapeMismatch):
        FactorGraph((x,), (factor("zero.empty", (), (0.0, 1.0)),))
    assert FactorGraph((x,), (factor("zero.valid", (), (0.0,)),)).factors[0].scope == ()
