from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    FactorId,
    Literal,
    Polarity,
    PredicateId,
    PredicateSignature,
    RoleId,
    RoleSpec,
    SortDef,
    SortId,
    SourceId,
    SymbolId,
    TypedEquality,
    VarId,
    VariableRef,
)


def _signature() -> tuple[SortId, SortId, PredicateSignature, RoleId, RoleId, RoleId]:
    entity = SortId("sort.entity")
    location = SortId("sort.location")
    subject = RoleId("role.subject")
    target = RoleId("role.target")
    place = RoleId("role.place")
    signature = PredicateSignature(
        PredicateId("predicate.transfer"),
        (
            RoleSpec(target, entity),
            RoleSpec(place, location, required=False),
            RoleSpec(subject, entity),
        ),
    )
    return entity, location, signature, subject, target, place


@pytest.mark.parametrize(
    "identifier_type",
    [SortId, SymbolId, VarId, RoleId, PredicateId, FactorId, SourceId],
)
def test_opaque_identifiers_are_frozen_and_accept_trimmed_nonempty_values(identifier_type) -> None:
    identifier = identifier_type("id.alpha")

    assert identifier.value == "id.alpha"
    with pytest.raises(FrozenInstanceError):
        identifier.value = "id.beta"  # type: ignore[misc]


@pytest.mark.parametrize("value", ["", " ", " id", "id ", "\tid", 1, None])
def test_opaque_identifiers_reject_blank_untrimmed_or_non_string_values(value: object) -> None:
    expected = TypeError if not isinstance(value, str) else ValueError

    with pytest.raises(expected):
        SortId(value)  # type: ignore[arg-type]


def test_different_opaque_identifier_types_do_not_compare_equal_for_same_value() -> None:
    assert SortId("same") != SymbolId("same")
    assert SymbolId("same") != VarId("same")


def test_sort_definition_canonicalizes_parents_and_rejects_duplicates_or_self_parent() -> None:
    parent_a = SortId("sort.a")
    parent_b = SortId("sort.b")
    child = SortDef(SortId("sort.child"), (parent_b, parent_a))

    assert child.parents == (parent_a, parent_b)
    with pytest.raises(ValueError, match="duplicate"):
        SortDef(SortId("sort.child"), (parent_a, parent_a))
    with pytest.raises(ValueError, match="itself"):
        SortDef(parent_a, (parent_a,))
    with pytest.raises(TypeError):
        SortDef(SortId("sort.child"), (RoleId("role.not-a-sort"),))  # type: ignore[arg-type]


def test_signature_canonicalizes_roles_and_rejects_duplicate_role_specifications() -> None:
    entity, location, signature, subject, target, place = _signature()

    assert tuple(role.id for role in signature.roles) == (place, subject, target)
    with pytest.raises(ValueError, match="duplicate"):
        PredicateSignature(
            PredicateId("predicate.invalid"),
            (RoleSpec(subject, entity), RoleSpec(subject, location)),
        )


def test_atom_canonicalizes_binding_enumeration_without_erasing_roles() -> None:
    entity, _, signature, subject, target, _ = _signature()
    first = ConstantRef(SymbolId("entity.first"), entity)
    second = ConstantRef(SymbolId("entity.second"), entity)

    atom_a = Atom(signature, (Binding(target, second), Binding(subject, first)))
    atom_b = Atom(signature, (Binding(subject, first), Binding(target, second)))

    assert atom_a == atom_b
    assert hash(atom_a) == hash(atom_b)
    assert tuple(binding.role for binding in atom_a.bindings) == (subject, target)


def test_swapping_subject_and_target_fillers_changes_atom() -> None:
    entity, _, signature, subject, target, _ = _signature()
    first = ConstantRef(SymbolId("entity.first"), entity)
    second = ConstantRef(SymbolId("entity.second"), entity)

    original = Atom(signature, (Binding(subject, first), Binding(target, second)))
    swapped = Atom(signature, (Binding(subject, second), Binding(target, first)))

    assert original != swapped


def test_atom_rejects_duplicate_missing_unexpected_and_wrong_sort_bindings() -> None:
    entity, location, signature, subject, target, place = _signature()
    entity_term = ConstantRef(SymbolId("entity.one"), entity)
    location_term = ConstantRef(SymbolId("location.one"), location)

    with pytest.raises(ValueError, match="duplicate"):
        Atom(signature, (Binding(subject, entity_term), Binding(subject, entity_term), Binding(target, entity_term)))
    with pytest.raises(ValueError, match="missing"):
        Atom(signature, (Binding(subject, entity_term),))
    with pytest.raises(ValueError, match="unexpected"):
        Atom(
            signature,
            (
                Binding(subject, entity_term),
                Binding(target, entity_term),
                Binding(RoleId("role.extra"), entity_term),
            ),
        )
    with pytest.raises(TypeError, match="sort"):
        Atom(signature, (Binding(subject, location_term), Binding(target, entity_term)))


def test_optional_role_may_be_absent_and_matching_optional_role_may_be_present() -> None:
    entity, location, signature, subject, target, place = _signature()
    entity_term = ConstantRef(SymbolId("entity.one"), entity)
    location_term = ConstantRef(SymbolId("location.one"), location)

    absent = Atom(signature, (Binding(subject, entity_term), Binding(target, entity_term)))
    present = Atom(
        signature,
        (
            Binding(subject, entity_term),
            Binding(target, entity_term),
            Binding(place, location_term),
        ),
    )

    assert len(absent.bindings) == 2
    assert len(present.bindings) == 3


def test_literal_requires_atom_and_known_polarity() -> None:
    entity, _, signature, subject, target, _ = _signature()
    term = ConstantRef(SymbolId("entity.one"), entity)
    atom = Atom(signature, (Binding(subject, term), Binding(target, term)))

    literal = Literal(atom, Polarity.NEGATIVE)
    assert literal.polarity is Polarity.NEGATIVE
    with pytest.raises(TypeError):
        Literal("not-an-atom", Polarity.POSITIVE)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Literal(atom, "positive")  # type: ignore[arg-type]


def test_typed_equality_requires_matching_sorts() -> None:
    entity = SortId("sort.entity")
    name = SortId("sort.name")
    entity_term = ConstantRef(SymbolId("entity.one"), entity)
    name_term = VariableRef(VarId("var.name"), name)

    equality = TypedEquality(entity_term, ConstantRef(SymbolId("entity.two"), entity))
    assert equality.left.sort == equality.right.sort == entity
    with pytest.raises(TypeError, match="sort"):
        TypedEquality(entity_term, name_term)


def test_external_display_labels_do_not_change_core_identity() -> None:
    entity = SortId("sort.entity")
    term = ConstantRef(SymbolId("entity.one"), entity)
    labels = {term.id: "first rendering"}
    before = (term, hash(term))

    labels[term.id] = "second rendering"

    assert (term, hash(term)) == before
    assert labels[term.id] == "second rendering"
