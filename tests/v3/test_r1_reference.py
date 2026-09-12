"""Reference-only tests; no compiler, factor solver, or mixture helper."""

from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from kotowake.v3.core.evidence import EvidenceState
from kotowake.v3.core.results import TruthQuery
from kotowake.v3.core.types import (
    Atom, Binding, ConstantRef, Literal, Polarity, PredicateId,
    PredicateSignature, RoleId, RoleSpec, SortId, SourceId, SymbolId,
    TypedEquality, VariableRef, VarId,
)
from kotowake.v3.connection.program import (
    AttributeSlot, FunctionSignature, MeaningProgram, SlotQuery, SortDomain,
    SourceBundle,
)
from kotowake.v3.connection.reference import evaluate_reference


ENTITY = SortId("entity")
NAME = SortId("name")
ENTITIES = tuple(SymbolId(f"entity.{index}") for index in range(5))
NAMES = (SymbolId("name.a"), SymbolId("name.b"), SymbolId("name.c"))
NAME_FUNCTION = FunctionSignature(PredicateId("name_of"), ENTITY, NAME)
DOMAINS = (SortDomain(ENTITY, ENTITIES), SortDomain(NAME, NAMES))


def slot(index):
    return AttributeSlot(VarId(f"slot.{index}"), NAME_FUNCTION, ConstantRef(ENTITIES[index], ENTITY))


def variable(index):
    return VariableRef(VarId(f"slot.{index}"), NAME)


def constant(index):
    return ConstantRef(NAMES[index], NAME)


def equality(left, right):
    return TypedEquality(left, right)


def program(statements=(), *, slot_count=3, query=None, sources=None):
    return MeaningProgram(
        DOMAINS, tuple(slot(index) for index in range(slot_count)),
        (SourceBundle(SourceId("source"), tuple(statements)),) if sources is None else sources,
        SlotQuery(VarId("slot.0")) if query is None else query,
    )


def test_unconstrained_slots_have_exact_uniform_marginal():
    result = evaluate_reference(program())
    assert result.domain == NAMES
    assert result.probabilities == (Fraction(1, 3),) * 3
    assert result.inconsistent is False


@pytest.mark.parametrize("pin", (0, 1, 2))
@pytest.mark.parametrize("reverse", (False, True))
def test_transitive_equality_propagates_each_constant_in_either_direction(pin, reverse):
    statements = (
        equality(variable(0), variable(1)),
        equality(variable(1), variable(2)),
        equality(variable(2), constant(pin)),
    )
    if reverse:
        statements = tuple(equality(item.right, item.left) for item in reversed(statements))
    result = evaluate_reference(program(statements))
    assert result.probabilities == tuple(Fraction(int(index == pin)) for index in range(3))
    assert result.inconsistent is False


def test_cycles_and_repeated_equalities_do_not_bias_unpinned_component():
    statements = (
        equality(variable(0), variable(1)),
        equality(variable(1), variable(2)),
        equality(variable(2), variable(0)),
        equality(variable(1), variable(0)),
        equality(variable(0), variable(0)),
    )
    assert evaluate_reference(program(statements)).probabilities == (Fraction(1, 3),) * 3


@pytest.mark.parametrize("statements", (
    (equality(variable(1), constant(0)),),
    (equality(variable(1), variable(2)),),
    (equality(variable(1), variable(2)), equality(variable(2), constant(1))),
))
def test_unrelated_component_cardinality_does_not_bias_query(statements):
    assert evaluate_reference(program(statements)).probabilities == (Fraction(1, 3),) * 3


@pytest.mark.parametrize("statements", (
    (equality(variable(0), constant(0)), equality(variable(0), constant(1))),
    (equality(variable(0), variable(1)), equality(variable(1), constant(0)), equality(variable(0), constant(1))),
    (equality(variable(1), constant(0)), equality(variable(1), constant(1))),
    (equality(constant(0), constant(1)),),
))
def test_any_inconsistent_component_makes_all_probabilities_zero(statements):
    result = evaluate_reference(program(statements))
    assert result.inconsistent is True
    assert result.domain == NAMES
    assert result.probabilities == (Fraction(0),) * 3


def test_constant_only_reflexive_equality_is_consistent():
    result = evaluate_reference(program((equality(constant(1), constant(1)),)))
    assert result.inconsistent is False
    assert result.probabilities == (Fraction(1, 3),) * 3


def ownership(owner=0, owned=1):
    owner_role, owned_role = RoleId("owner"), RoleId("owned")
    signature = PredicateSignature(PredicateId("owns"), (
        RoleSpec(owner_role, ENTITY), RoleSpec(owned_role, ENTITY),
    ))
    return Atom(signature, (
        Binding(owner_role, ConstantRef(ENTITIES[owner], ENTITY)),
        Binding(owned_role, ConstantRef(ENTITIES[owned], ENTITY)),
    ))


@pytest.mark.parametrize("polarities,state", (
    ((), EvidenceState.N),
    ((Polarity.POSITIVE,), EvidenceState.T),
    ((Polarity.NEGATIVE,), EvidenceState.F),
    ((Polarity.POSITIVE, Polarity.NEGATIVE), EvidenceState.B),
))
def test_ground_evidence_is_a_deterministic_four_state_join(polarities, state):
    atom = ownership()
    statements = tuple(Literal(atom, polarity) for polarity in polarities)
    result = evaluate_reference(program(statements, slot_count=0, query=TruthQuery(atom)))
    assert result.domain == (EvidenceState.N, EvidenceState.T, EvidenceState.F, EvidenceState.B)
    assert result.probabilities == tuple(Fraction(int(value is state)) for value in result.domain)
    assert result.inconsistent is False


def test_role_swapped_atom_does_not_support_the_query():
    statement = Literal(ownership(), Polarity.POSITIVE)
    result = evaluate_reference(program((statement,), slot_count=0, query=TruthQuery(ownership(1, 0))))
    assert result.probabilities == (Fraction(1), Fraction(0), Fraction(0), Fraction(0))


def test_repeated_positive_sources_do_not_outvote_one_negative_source():
    atom = ownership()
    sources = tuple(
        SourceBundle(SourceId(f"source.{index}"), (Literal(atom, polarity),))
        for index, polarity in enumerate((Polarity.POSITIVE, Polarity.POSITIVE, Polarity.NEGATIVE))
    )
    result = evaluate_reference(program(slot_count=0, query=TruthQuery(atom), sources=sources))
    assert result.probabilities == (Fraction(0), Fraction(0), Fraction(0), Fraction(1))


def test_unrelated_equality_conflict_invalidates_even_truth_query():
    atom = ownership()
    statements = (
        Literal(atom, Polarity.POSITIVE),
        equality(variable(1), constant(0)),
        equality(variable(1), constant(1)),
    )
    result = evaluate_reference(program(statements, query=TruthQuery(atom)))
    assert result.inconsistent is True
    assert result.probabilities == (Fraction(0),) * 4


def test_evidence_contradiction_does_not_invalidate_unrelated_value_query():
    atom = ownership()
    statements = (
        equality(variable(0), constant(2)),
        Literal(atom, Polarity.POSITIVE), Literal(atom, Polarity.NEGATIVE),
    )
    result = evaluate_reference(program(statements))
    assert result.inconsistent is False
    assert result.probabilities == (Fraction(0), Fraction(0), Fraction(1))


def test_same_symbol_spelling_in_distinct_sorts_does_not_merge_components():
    same = SymbolId("same")
    entity_function = FunctionSignature(PredicateId("entity_of"), ENTITY, ENTITY)
    name_slot = AttributeSlot(VarId("n"), NAME_FUNCTION, ConstantRef(same, ENTITY))
    entity_slot = AttributeSlot(VarId("e"), entity_function, ConstantRef(same, ENTITY))
    mixed = MeaningProgram(
        (SortDomain(ENTITY, (same, SymbolId("entity.other"))),
         SortDomain(NAME, (same, SymbolId("name.other")))),
        (name_slot, entity_slot),
        (SourceBundle(SourceId("s"), (
            equality(VariableRef(entity_slot.id, ENTITY), ConstantRef(same, ENTITY)),
        )),),
        SlotQuery(name_slot.id),
    )
    result = evaluate_reference(mixed)
    assert result.probabilities == (Fraction(1, 2), Fraction(1, 2))
    assert result.inconsistent is False


def test_result_is_frozen_and_wrong_input_type_is_rejected():
    result = evaluate_reference(program())
    with pytest.raises(FrozenInstanceError):
        result.inconsistent = True
    with pytest.raises(TypeError):
        evaluate_reference("not a meaning program")
