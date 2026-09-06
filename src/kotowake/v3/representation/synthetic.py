"""Fixed opaque typed corpus for V3-M2."""

from __future__ import annotations

from dataclasses import dataclass

from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    PredicateId,
    PredicateSignature,
    RoleId,
    RoleSpec,
    SortId,
    SymbolId,
)

from .common import M2Error, M2Registry


@dataclass(frozen=True, slots=True)
class SyntheticCase:
    case_index: int
    atom: Atom

    def __post_init__(self) -> None:
        if type(self.case_index) is not int or not 0 <= self.case_index < 192:
            raise ValueError("case_index must be a built-in int from 0 through 191")
        if not isinstance(self.atom, Atom):
            raise TypeError("atom must be Atom")


@dataclass(frozen=True, slots=True)
class M2Corpus:
    registry: M2Registry
    train: tuple[SyntheticCase, ...]
    dev_eval: tuple[SyntheticCase, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.registry, M2Registry):
            raise TypeError("registry must be M2Registry")
        if not isinstance(self.train, tuple) or not isinstance(self.dev_eval, tuple):
            raise TypeError("M2 corpus partitions must be tuples")
        if any(not isinstance(case, SyntheticCase) for case in self.train + self.dev_eval):
            raise TypeError("M2 corpus entries must be SyntheticCase")
        if tuple(case.case_index for case in self.train) != tuple(range(128)):
            raise ValueError("M2 train must contain case indexes 0 through 127")
        if tuple(case.case_index for case in self.dev_eval) != tuple(range(128, 192)):
            raise ValueError("M2 dev_eval must contain case indexes 128 through 191")
        if {case.atom for case in self.train}.intersection(case.atom for case in self.dev_eval):
            raise M2Error("M2 partitions must have zero canonical atom overlap")


def _build_registry() -> M2Registry:
    sort = SortId("sort.m2")
    predicates = tuple(
        PredicateId(f"predicate.p{predicate}.arity{arity}")
        for predicate in range(7)
        for arity in range(2, 8)
    )
    roles = tuple(RoleId(f"role.r{index}") for index in range(7))
    constants = tuple(
        ConstantRef(SymbolId(f"symbol.f{index:03d}"), sort)
        for index in range(64)
    )
    return M2Registry(predicates, roles, constants)


def _build_case(case_index: int, registry: M2Registry) -> SyntheticCase:
    arity = 2 + (case_index % 6)
    predicate = PredicateId(f"predicate.p{case_index % 7}.arity{arity}")
    shared_sort = registry.constants[0].sort
    roles = registry.role_ids[:arity]
    signature = PredicateSignature(
        predicate,
        tuple(RoleSpec(role, shared_sort, required=True) for role in roles),
    )
    bindings = tuple(
        Binding(role, registry.constants[(13 * case_index + 17 * position) % 64])
        for position, role in enumerate(roles)
    )
    return SyntheticCase(case_index, Atom(signature, bindings))


def build_m2_corpus() -> M2Corpus:
    registry = _build_registry()
    cases = tuple(_build_case(index, registry) for index in range(192))
    return M2Corpus(registry, cases[:128], cases[128:])


__all__ = ["M2Corpus", "SyntheticCase", "build_m2_corpus"]
