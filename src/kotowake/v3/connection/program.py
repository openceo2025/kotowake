"""Finite, explicitly injected meaning programs. No surface-language guesses."""
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import json

from ..core import (
    SortId, SymbolId, PredicateId, VarId, SourceId, ConstantRef, VariableRef,
    TypedEquality, Literal, TruthQuery, EvidenceState,
)


def canonical_key(value):
    """Version-local structural encoding, not a semantic truth certificate."""
    def encode(x):
        if isinstance(x, Enum):
            return [type(x).__name__, x.name]
        if is_dataclass(x):
            return [type(x).__name__, [[f.name, encode(getattr(x, f.name))] for f in fields(x)]]
        if isinstance(x, tuple):
            return [encode(v) for v in x]
        return x
    return json.dumps(encode(value), ensure_ascii=False, separators=(",", ":"))


def _tuple(value, cls):
    if type(value) is not tuple or any(not isinstance(x, cls) for x in value):
        raise TypeError(f"expected tuple of {cls}")


def _type(value, cls):
    if not isinstance(value, cls):
        raise TypeError(f"expected {cls.__name__}")


class SourceConflict(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SortDomain:
    sort: SortId
    values: tuple[SymbolId, ...]

    def __post_init__(self):
        _type(self.sort, SortId)
        _tuple(self.values, SymbolId)
        if not self.values or len(set(self.values)) != len(self.values):
            raise ValueError("domain must be nonempty and unique")
        object.__setattr__(self, "values", tuple(sorted(self.values, key=lambda x: x.value)))


@dataclass(frozen=True, slots=True)
class FunctionSignature:
    id: PredicateId
    input_sort: SortId
    output_sort: SortId

    def __post_init__(self):
        _type(self.id, PredicateId)
        _type(self.input_sort, SortId)
        _type(self.output_sort, SortId)


@dataclass(frozen=True, slots=True)
class AttributeSlot:
    id: VarId
    function: FunctionSignature
    entity: ConstantRef

    def __post_init__(self):
        _type(self.id, VarId)
        _type(self.function, FunctionSignature)
        _type(self.entity, ConstantRef)
        if self.entity.sort != self.function.input_sort:
            raise ValueError("attribute entity sort mismatch")


@dataclass(frozen=True, slots=True)
class SourceBundle:
    source_id: SourceId
    statements: tuple[TypedEquality | Literal, ...]

    def __post_init__(self):
        _type(self.source_id, SourceId)
        _tuple(self.statements, (TypedEquality, Literal))
        normalized = []
        for s in self.statements:
            if isinstance(s, TypedEquality) and canonical_key(s.left) > canonical_key(s.right):
                s = TypedEquality(s.right, s.left)
            normalized.append(s)
        object.__setattr__(self, "statements", tuple(sorted(set(normalized), key=canonical_key)))


@dataclass(frozen=True, slots=True)
class SlotQuery:
    slot_id: VarId

    def __post_init__(self):
        _type(self.slot_id, VarId)


@dataclass(frozen=True, slots=True)
class MeaningProgram:
    domains: tuple[SortDomain, ...]
    slots: tuple[AttributeSlot, ...]
    sources: tuple[SourceBundle, ...]
    query: SlotQuery | TruthQuery

    def __post_init__(self):
        _tuple(self.domains, SortDomain)
        _tuple(self.slots, AttributeSlot)
        _tuple(self.sources, SourceBundle)
        if not isinstance(self.query, (SlotQuery, TruthQuery)):
            raise TypeError("invalid meaning query")
        domains = {d.sort: d.values for d in self.domains}
        slots = {s.id: s for s in self.slots}
        if len(domains) != len(self.domains) or len(slots) != len(self.slots):
            raise ValueError("duplicate sort or slot declaration")

        def constant(c):
            if not isinstance(c, ConstantRef) or c.id not in domains.get(c.sort, ()):
                raise ValueError("unregistered constant or nonground atom")

        functions, identities = {}, set()
        for s in self.slots:
            constant(s.entity)
            if s.function.output_sort not in domains:
                raise ValueError("unregistered output sort")
            previous = functions.setdefault(s.function.id, s.function)
            identity = (s.function.id, s.entity)
            if previous != s.function or identity in identities:
                raise ValueError("inconsistent function or duplicate attribute")
            identities.add(identity)
        sources = {}
        for s in self.sources:
            if sources.setdefault(s.source_id, s) != s:
                raise SourceConflict("source ID reused with different statements")
        predicates = {}

        def atom(a):
            if any(role.sort not in domains for role in a.signature.roles):
                raise ValueError("unregistered predicate role sort")
            if a.signature.id in functions or predicates.setdefault(a.signature.id, a.signature) != a.signature:
                raise ValueError("predicate signature conflict")
            for b in a.bindings:
                constant(b.term)

        for source in sources.values():
            for statement in source.statements:
                if isinstance(statement, Literal):
                    atom(statement.atom)
                else:
                    for term in (statement.left, statement.right):
                        if isinstance(term, ConstantRef):
                            constant(term)
                        elif (term.id not in slots or slots[term.id].function.output_sort != term.sort):
                            raise ValueError("unregistered variable or wrong sort")
        if isinstance(self.query, SlotQuery):
            if self.query.slot_id not in slots:
                raise ValueError("unknown query slot")
        else:
            atom(self.query.atom)
        object.__setattr__(self, "domains", tuple(sorted(self.domains, key=lambda d: d.sort.value)))
        object.__setattr__(self, "slots", tuple(sorted(self.slots, key=lambda s: s.id.value)))
        object.__setattr__(self, "sources", tuple(sorted(sources.values(), key=lambda s: s.source_id.value)))


def add_source(program: MeaningProgram, source: SourceBundle) -> MeaningProgram:
    _type(program, MeaningProgram)
    _type(source, SourceBundle)
    return MeaningProgram(program.domains, program.slots, program.sources + (source,), program.query)


def answer_space(program: MeaningProgram):
    if isinstance(program.query, TruthQuery):
        return None, tuple(EvidenceState)
    slot = next(s for s in program.slots if s.id == program.query.slot_id)
    return slot.function.output_sort, next(d.values for d in program.domains if d.sort == slot.function.output_sort)
