"""Independent finite-program reference, using equality components only.

This module shares immutable semantic input types, but never constructs factor
tables or calls the compiler, mixture evaluator, or M1 inference. Every equality
component chooses one value from the intersection of its declared domains and
constant pins. Independent components therefore cannot bias a query component.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ..core.evidence import EvidenceState
from ..core.types import ConstantRef, Literal, Polarity, SymbolId, TypedEquality, VariableRef
from .program import MeaningProgram, SlotQuery


@dataclass(frozen=True, slots=True)
class ReferenceResult:
    domain: tuple[SymbolId | EvidenceState, ...]
    probabilities: tuple[Fraction, ...]
    inconsistent: bool


def evaluate_reference(program: MeaningProgram) -> ReferenceResult:
    """Derive exact rational query probabilities without assignment enumeration.

An inconsistent component anywhere invalidates the complete program, including
when the query is an unrelated slot or a ground evidence atom. Evidence joins
are deterministic observations and never introduce hard equality constraints.
"""
    if not isinstance(program, MeaningProgram):
        raise TypeError("program must be MeaningProgram")

    domains = {item.sort: frozenset(item.values) for item in program.domains}
    variables = {
        slot.id: VariableRef(slot.id, slot.function.output_sort)
        for slot in program.slots
    }
    if isinstance(program.query, SlotQuery):
        target = variables[program.query.slot_id]
        answer_domain = tuple(sorted(domains[target.sort], key=lambda value: value.value))
    else:
        target = None
        answer_domain = (EvidenceState.N, EvidenceState.T, EvidenceState.F, EvidenceState.B)

    # Equality is an undirected graph over typed terms, not over identifier text.
    adjacency: dict[VariableRef | ConstantRef, set[VariableRef | ConstantRef]] = {
        variable: set() for variable in variables.values()
    }
    for source in program.sources:
        for statement in source.statements:
            if isinstance(statement, TypedEquality):
                adjacency.setdefault(statement.left, set()).add(statement.right)
                adjacency.setdefault(statement.right, set()).add(statement.left)

    allowed_by_term: dict[VariableRef | ConstantRef, frozenset[SymbolId]] = {}
    for start in adjacency:
        if start in allowed_by_term:
            continue
        pending = [start]
        component: set[VariableRef | ConstantRef] = set()
        while pending:
            term = pending.pop()
            if term in component:
                continue
            component.add(term)
            pending.extend(adjacency[term] - component)

        allowed = set(domains[start.sort])
        for term in component:
            allowed.intersection_update(domains[term.sort])
            if isinstance(term, ConstantRef):
                allowed.intersection_update((term.id,))
        if not allowed:
            return ReferenceResult(
                answer_domain, tuple(Fraction(0) for _ in answer_domain), True,
            )
        frozen_allowed = frozenset(allowed)
        for term in component:
            allowed_by_term[term] = frozen_allowed

    if target is not None:
        allowed = allowed_by_term[target]
        share = Fraction(1, len(allowed))
        probabilities = tuple(share if value in allowed else Fraction(0) for value in answer_domain)
    else:
        positive = False
        negative = False
        for source in program.sources:
            for statement in source.statements:
                if isinstance(statement, Literal) and statement.atom == program.query.atom:
                    positive = positive or statement.polarity is Polarity.POSITIVE
                    negative = negative or statement.polarity is Polarity.NEGATIVE
        state = EvidenceState((int(positive), int(negative)))
        probabilities = tuple(Fraction(int(value is state)) for value in answer_domain)

    return ReferenceResult(answer_domain, probabilities, False)


__all__ = ["ReferenceResult", "evaluate_reference"]
