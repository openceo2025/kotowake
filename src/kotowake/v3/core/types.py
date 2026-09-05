"""Typed semantic objects for the V3 mathematical core.

Identifiers are opaque: this module compares them but never derives meaning
from their textual values. Japanese parsing belongs to a later boundary layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class _OpaqueId:
    """Base class for typed, opaque identifiers."""

    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str):
            raise TypeError("opaque identifier value must be a string")
        if not self.value or self.value != self.value.strip():
            raise ValueError("opaque identifier value must be non-empty and already trimmed")


@dataclass(frozen=True, slots=True)
class SortId(_OpaqueId):
    """Identifier for a value sort."""


@dataclass(frozen=True, slots=True)
class SymbolId(_OpaqueId):
    """Identifier for a constant symbol."""


@dataclass(frozen=True, slots=True)
class VarId(_OpaqueId):
    """Identifier for a variable."""


@dataclass(frozen=True, slots=True)
class RoleId(_OpaqueId):
    """Identifier for a labelled predicate argument role."""


@dataclass(frozen=True, slots=True)
class PredicateId(_OpaqueId):
    """Identifier for a typed predicate signature."""


@dataclass(frozen=True, slots=True)
class FactorId(_OpaqueId):
    """Identifier for a future factor-graph factor."""


@dataclass(frozen=True, slots=True)
class SourceId(_OpaqueId):
    """Identifier for the source of evidence or a factor."""


def _require_instance(value: object, expected_type: type[object], label: str) -> None:
    if not isinstance(value, expected_type):
        raise TypeError(f"{label} must be {expected_type.__name__}")


def _require_tuple(value: object, label: str) -> tuple[object, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{label} must be a tuple")
    return value


@dataclass(frozen=True, slots=True)
class SortDef:
    """A sort and its directly declared parent sorts."""

    id: SortId
    parents: tuple[SortId, ...] = ()

    def __post_init__(self) -> None:
        _require_instance(self.id, SortId, "sort id")
        parents = _require_tuple(self.parents, "sort parents")
        for parent in parents:
            _require_instance(parent, SortId, "sort parent")
        if self.id in parents:
            raise ValueError("a sort cannot be a parent of itself")
        if len(set(parents)) != len(parents):
            raise ValueError("duplicate sort parent")
        object.__setattr__(self, "parents", tuple(sorted(parents, key=lambda parent: parent.value)))


@dataclass(frozen=True, slots=True)
class ConstantRef:
    """A constant term with an explicitly declared sort."""

    id: SymbolId
    sort: SortId

    def __post_init__(self) -> None:
        _require_instance(self.id, SymbolId, "constant id")
        _require_instance(self.sort, SortId, "constant sort")


@dataclass(frozen=True, slots=True)
class VariableRef:
    """A variable term with an explicitly declared sort."""

    id: VarId
    sort: SortId

    def __post_init__(self) -> None:
        _require_instance(self.id, VarId, "variable id")
        _require_instance(self.sort, SortId, "variable sort")


Term: TypeAlias = ConstantRef | VariableRef


def _require_term(value: object, label: str) -> None:
    if not isinstance(value, (ConstantRef, VariableRef)):
        raise TypeError(f"{label} must be ConstantRef or VariableRef")


@dataclass(frozen=True, slots=True)
class RoleSpec:
    """The required sort and optionality of one predicate role."""

    id: RoleId
    sort: SortId
    required: bool = True

    def __post_init__(self) -> None:
        _require_instance(self.id, RoleId, "role id")
        _require_instance(self.sort, SortId, "role sort")
        if not isinstance(self.required, bool):
            raise TypeError("role required must be bool")


@dataclass(frozen=True, slots=True)
class PredicateSignature:
    """A predicate identifier and the typed roles it accepts."""

    id: PredicateId
    roles: tuple[RoleSpec, ...]

    def __post_init__(self) -> None:
        _require_instance(self.id, PredicateId, "predicate id")
        roles = _require_tuple(self.roles, "predicate roles")
        for role in roles:
            _require_instance(role, RoleSpec, "predicate role")
        role_ids = tuple(role.id for role in roles)
        if len(set(role_ids)) != len(role_ids):
            raise ValueError("duplicate role specification")
        object.__setattr__(self, "roles", tuple(sorted(roles, key=lambda role: role.id.value)))


@dataclass(frozen=True, slots=True)
class Binding:
    """One directional role-to-term assignment."""

    role: RoleId
    term: Term

    def __post_init__(self) -> None:
        _require_instance(self.role, RoleId, "binding role")
        _require_term(self.term, "binding term")


@dataclass(frozen=True, slots=True)
class Atom:
    """A predicate application with canonicalized, validated role bindings."""

    signature: PredicateSignature
    bindings: tuple[Binding, ...]

    def __post_init__(self) -> None:
        _require_instance(self.signature, PredicateSignature, "atom signature")
        bindings = _require_tuple(self.bindings, "atom bindings")
        for binding in bindings:
            _require_instance(binding, Binding, "atom binding")

        role_specs = {role.id: role for role in self.signature.roles}
        seen_roles: set[RoleId] = set()
        for binding in bindings:
            if binding.role in seen_roles:
                raise ValueError("duplicate atom binding role")
            seen_roles.add(binding.role)

            role_spec = role_specs.get(binding.role)
            if role_spec is None:
                raise ValueError("unexpected atom binding role")
            if binding.term.sort != role_spec.sort:
                raise TypeError("atom binding term sort does not match role sort")

        missing = [role.id for role in self.signature.roles if role.required and role.id not in seen_roles]
        if missing:
            missing_names = ", ".join(role.value for role in missing)
            raise ValueError(f"missing required atom binding role: {missing_names}")

        object.__setattr__(self, "bindings", tuple(sorted(bindings, key=lambda binding: binding.role.value)))


class Polarity(Enum):
    """The explicit polarity of a literal."""

    POSITIVE = "positive"
    NEGATIVE = "negative"


@dataclass(frozen=True, slots=True)
class Literal:
    """An atom plus explicit polarity; truth evidence is represented elsewhere."""

    atom: Atom
    polarity: Polarity

    def __post_init__(self) -> None:
        _require_instance(self.atom, Atom, "literal atom")
        _require_instance(self.polarity, Polarity, "literal polarity")


@dataclass(frozen=True, slots=True)
class TypedEquality:
    """Equality relation that is legal only for terms with the same sort."""

    left: Term
    right: Term

    def __post_init__(self) -> None:
        _require_term(self.left, "equality left term")
        _require_term(self.right, "equality right term")
        if self.left.sort != self.right.sort:
            raise TypeError("typed equality requires terms with the same sort")


__all__ = [
    "Atom",
    "Binding",
    "ConstantRef",
    "FactorId",
    "Literal",
    "Polarity",
    "PredicateId",
    "PredicateSignature",
    "RoleId",
    "RoleSpec",
    "SortDef",
    "SortId",
    "SourceId",
    "SymbolId",
    "Term",
    "TypedEquality",
    "VarId",
    "VariableRef",
]
