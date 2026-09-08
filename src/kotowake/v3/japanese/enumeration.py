"""Bounded, deterministic Japanese meaning-candidate enumeration for M3-C.

The enumerator turns one segmented utterance into a validated
``MeaningCandidateSet`` at ``k = 4``. It performs no learning, reads no gold,
split, or metric, and never inspects the characters of a typed identifier to
prefer one reading over another: ambiguity that the particles and the predicate
signature leave open is reported, not guessed away.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    Literal,
    Polarity,
    RoleId,
    TypedEquality,
    VarId,
    VariableRef,
)

from kotowake.v3.semantics import (
    DiagnosticCode,
    FillerIntent,
    MeaningCandidate,
    MeaningCandidateSet,
    MeaningElementKind,
    MeaningElementRef,
    MeaningGraph,
    SourceSpan,
    TruthIntent,
)
from kotowake.v3.semantics.serialization import graph_canonical_bytes

from kotowake.v3.japanese.registry import (
    OWNED,
    OWNER,
    PARTICLE_ROLES,
    PARTICLE_ROLE_WEIGHT,
    POSSESSION_PREDICATE,
    SORT,
    constant,
    permitted_roles,
    required_roles,
    signature,
)
from kotowake.v3.japanese.segmentation import (
    StructureError,
    Token,
    TokenKind,
    predicate_of,
    segment,
)

REQUESTED_K = 4

_VARIABLE_KINDS = (TokenKind.ANAPHOR, TokenKind.INTERROGATIVE)


@dataclass(frozen=True, slots=True)
class Possession:
    """`X の Y`: the owner noun and the link token that introduced it."""

    owner: Token
    link: Token


@dataclass(frozen=True, slots=True)
class RelativeClause:
    """A modifier clause and the chunks minimal attachment gave it."""

    predicate: Token
    chunks: tuple["Chunk", ...]


Modifier = Possession | RelativeClause


@dataclass(frozen=True, slots=True)
class Chunk:
    """One noun phrase and its case particle."""

    head: Token
    particle: Token
    modifier: Modifier | None


@dataclass(frozen=True, slots=True)
class Clause:
    """The parsed shape of one utterance."""

    chunks: tuple[Chunk, ...]
    predicate: Token
    question: Token | None


@dataclass(frozen=True, slots=True)
class _Slot:
    """One chunk's filler and the modifier material it contributed."""

    chunk: Chunk
    variable: VariableRef | None
    literals: tuple[tuple[Literal, Token], ...]
    equalities: tuple[tuple[TypedEquality, Token], ...]
    antecedents: tuple[ConstantRef, ...]

    @property
    def is_anaphor(self) -> bool:
        return self.chunk.head.kind is TokenKind.ANAPHOR

    @property
    def is_interrogative(self) -> bool:
        return self.chunk.head.kind is TokenKind.INTERROGATIVE

    @property
    def filler(self) -> ConstantRef | VariableRef:
        if self.variable is not None:
            return self.variable
        return constant(self.chunk.head.surface)


def _parse_noun_phrase(tokens: tuple[Token, ...], index: int) -> tuple[Token, Possession | None, int]:
    head = tokens[index]
    if head.kind not in (TokenKind.NOUN,) + _VARIABLE_KINDS:
        raise StructureError("a chunk must start with a noun, an anaphor, or an interrogative")
    if (
        head.kind is TokenKind.NOUN
        and index + 2 < len(tokens)
        and tokens[index + 1].kind is TokenKind.LINK
        and tokens[index + 2].kind is TokenKind.NOUN
    ):
        return tokens[index + 2], Possession(head, tokens[index + 1]), index + 3
    return head, None, index + 1


def parse(tokens: tuple[Token, ...]) -> Clause:
    """Parse one token stream into a clause, or fail closed."""
    if not tokens:
        raise StructureError("an utterance requires at least one token")
    predicate_positions = [
        position for position, token in enumerate(tokens) if token.kind is TokenKind.PREDICATE
    ]
    if not predicate_positions:
        raise StructureError("an utterance requires a predicate form")
    final = predicate_positions[-1]

    question: Token | None = None
    if final + 1 < len(tokens):
        if tokens[final + 1].kind is not TokenKind.QUESTION or final + 2 != len(tokens):
            raise StructureError("only a sentence-final question marker may follow the predicate")
        question = tokens[final + 1]

    pending: list[Chunk] = []
    index = 0
    while index < final:
        modifier: Modifier | None
        if tokens[index].kind is TokenKind.PREDICATE:
            head, modifier, index = _parse_relative_clause(tokens, index, final, pending)
        else:
            head, modifier, index = _parse_noun_phrase(tokens, index)
        if index >= final or tokens[index].kind is not TokenKind.PARTICLE:
            raise StructureError("every chunk requires a case particle")
        pending.append(Chunk(head, tokens[index], modifier))
        index += 1
    return Clause(tuple(pending), tokens[final], question)


def _parse_relative_clause(
    tokens: tuple[Token, ...], index: int, final: int, pending: list[Chunk]
) -> tuple[Token, RelativeClause, int]:
    """Attach the fewest preceding chunks the embedded signature needs."""
    if index + 1 >= final or tokens[index + 1].kind is not TokenKind.NOUN:
        raise StructureError("a non-final predicate must head a relative clause")
    embedded, _ = predicate_of(tokens[index])
    needed = len(required_roles(embedded)) - 1
    if needed < 0 or needed > len(pending):
        raise StructureError("relative clause has too few chunks for its signature")
    taken = tuple(pending[len(pending) - needed :]) if needed else ()
    if any(chunk.modifier is not None for chunk in taken):
        raise StructureError("nested modifiers are outside the pinned M3-C structure")
    del pending[len(pending) - needed :]
    return tokens[index + 1], RelativeClause(tokens[index], taken), index + 2


def _role_options(chunk: Chunk, predicate: str) -> tuple[str, ...]:
    permitted = permitted_roles(predicate)
    roles = tuple(role for role in PARTICLE_ROLES[chunk.particle.surface] if role in permitted)
    if not roles:
        raise StructureError("a case particle proposes no role this predicate accepts")
    return roles


def _assignments(chunks: tuple[Chunk, ...], predicate: str) -> tuple[tuple[str, ...], ...]:
    """Every injective role assignment that fills each required role once."""
    options = [_role_options(chunk, predicate) for chunk in chunks]
    required = set(required_roles(predicate))
    results: list[tuple[str, ...]] = []
    for combination in itertools.product(*options) if options else [()]:
        if len(set(combination)) != len(combination):
            continue
        if not required <= set(combination):
            continue
        results.append(combination)
    return tuple(results)


def _weight(chunks: tuple[Chunk, ...], combination: tuple[str, ...]) -> int:
    total = 1
    for chunk, role in zip(chunks, combination):
        total *= PARTICLE_ROLE_WEIGHT[(chunk.particle.surface, role)]
    return total


def _atom(predicate: str, bindings: dict[str, ConstantRef | VariableRef]) -> Atom:
    return Atom(
        signature(predicate),
        tuple(Binding(RoleId(role), term) for role, term in bindings.items()),
    )


def _chunk_constants(chunk: Chunk) -> tuple[ConstantRef, ...]:
    """Every constant this chunk introduces, modifier material included."""
    items: list[ConstantRef] = []
    if isinstance(chunk.modifier, Possession):
        items.append(constant(chunk.modifier.owner.surface))
        items.append(constant(chunk.head.surface))
    elif isinstance(chunk.modifier, RelativeClause):
        for embedded in chunk.modifier.chunks:
            items.extend(_chunk_constants(embedded))
        items.append(constant(chunk.head.surface))
    elif chunk.head.kind is TokenKind.NOUN:
        items.append(constant(chunk.head.surface))
    return tuple(items)


def _relative_clause_literal(modifier: RelativeClause, variable: VariableRef) -> tuple[Literal, Token]:
    """Fill the embedded clause and let the head take its single gap role."""
    predicate, polarity = predicate_of(modifier.predicate)
    usable: list[tuple[tuple[str, ...], str]] = []
    for combination in _embedded_assignments(modifier.chunks, predicate):
        remaining = set(required_roles(predicate)) - set(combination)
        if len(remaining) == 1:
            usable.append((combination, remaining.pop()))
    if len(usable) != 1:
        raise StructureError("a relative clause must leave exactly one gap role")
    combination, gap = usable[0]
    bindings: dict[str, ConstantRef | VariableRef] = {gap: variable}
    for chunk, role in zip(modifier.chunks, combination):
        if chunk.head.kind is not TokenKind.NOUN:
            raise StructureError("only nouns may fill a relative clause role in M3-C")
        bindings[role] = constant(chunk.head.surface)
    return Literal(_atom(predicate, bindings), polarity), modifier.predicate


def _embedded_assignments(chunks: tuple[Chunk, ...], predicate: str) -> tuple[tuple[str, ...], ...]:
    """Injective assignments that leave the head's gap role open."""
    options = [_role_options(chunk, predicate) for chunk in chunks]
    results: list[tuple[str, ...]] = []
    for combination in itertools.product(*options) if options else [()]:
        if len(set(combination)) == len(combination):
            results.append(combination)
    return tuple(results)


def _build_slots(clause: Clause) -> tuple[_Slot, ...]:
    """Fillers, modifier literals, equalities, and antecedent sets, once."""
    available: list[ConstantRef] = []
    for chunk in clause.chunks:
        available.extend(_chunk_constants(chunk))
    antecedents = tuple(
        sorted(set(available), key=lambda item: (item.sort.value, item.id.value))
    )

    slots: list[_Slot] = []
    counter = 0
    for chunk in clause.chunks:
        variable: VariableRef | None = None
        if chunk.modifier is not None or chunk.head.kind in _VARIABLE_KINDS:
            variable = VariableRef(VarId(f"v{counter}"), SORT)
            counter += 1
        literals: tuple[tuple[Literal, Token], ...] = ()
        equalities: tuple[tuple[TypedEquality, Token], ...] = ()
        slot_antecedents: tuple[ConstantRef, ...] = ()
        if isinstance(chunk.modifier, Possession):
            literals = (
                (
                    Literal(
                        _atom(
                            POSSESSION_PREDICATE,
                            {OWNER: constant(chunk.modifier.owner.surface), OWNED: variable},
                        ),
                        Polarity.POSITIVE,
                    ),
                    chunk.modifier.link,
                ),
            )
            equalities = ((TypedEquality(variable, constant(chunk.head.surface)), chunk.head),)
        elif isinstance(chunk.modifier, RelativeClause):
            literals = (_relative_clause_literal(chunk.modifier, variable),)
            equalities = ((TypedEquality(variable, constant(chunk.head.surface)), chunk.head),)
        elif chunk.head.kind is TokenKind.ANAPHOR:
            slot_antecedents = antecedents
        slots.append(_Slot(chunk, variable, literals, equalities, slot_antecedents))
    return tuple(slots)


def _local_variables(
    literals: tuple[Literal, ...],
    equalities: tuple[TypedEquality, ...],
    query_literal: Literal | None,
    target: VariableRef | None,
) -> tuple[VariableRef, ...]:
    counts: dict[VariableRef, int] = {}

    def count(term: object) -> None:
        if isinstance(term, VariableRef):
            counts[term] = counts.get(term, 0) + 1

    for item in literals:
        for binding in item.atom.bindings:
            count(binding.term)
    for item in equalities:
        count(item.left)
        count(item.right)
    if query_literal is not None:
        for binding in query_literal.atom.bindings:
            count(binding.term)
    return tuple(
        sorted(
            (item for item, total in counts.items() if total >= 2 and item != target),
            key=lambda item: (item.sort.value, item.id.value),
        )
    )


def _unresolved(graph: MeaningGraph) -> tuple[VariableRef, ...]:
    variables: set[VariableRef] = set()

    def collect(term: object) -> None:
        if isinstance(term, VariableRef):
            variables.add(term)

    for item in graph.literals:
        for binding in item.atom.bindings:
            collect(binding.term)
    for item in graph.equalities:
        collect(item.left)
        collect(item.right)
    if graph.query is not None:
        for binding in graph.query.literal.atom.bindings:
            collect(binding.term)
    excluded = set(graph.local_variables)
    if isinstance(graph.query, FillerIntent):
        excluded.add(graph.query.target)
    return tuple(sorted(variables - excluded, key=lambda item: (item.sort.value, item.id.value)))


@dataclass(frozen=True, slots=True)
class _Reading:
    """One built graph, its fixed weight, and the tokens that grounded it."""

    graph: MeaningGraph
    weight: int
    literal_tokens: tuple[tuple[Literal, Token], ...]
    equality_tokens: tuple[tuple[TypedEquality, Token], ...]
    query_token: Token


def _readings(clause: Clause, slots: tuple[_Slot, ...], assignments: tuple[tuple[str, ...], ...]) -> tuple[_Reading, ...]:
    predicate, polarity = predicate_of(clause.predicate)
    chunks = tuple(slot.chunk for slot in slots)
    anaphors = tuple(slot for slot in slots if slot.is_anaphor)
    interrogatives = tuple(slot for slot in slots if slot.is_interrogative)
    if len(interrogatives) > 1:
        raise StructureError("more than one interrogative is outside the pinned M3-C structure")
    target = interrogatives[0].variable if interrogatives else None

    resolutions: list[tuple[ConstantRef | None, ...]] = [
        slot.antecedents if slot.antecedents else (None,) for slot in anaphors
    ]

    readings: list[_Reading] = []
    for combination in assignments:
        weight = _weight(chunks, combination)
        for resolution in itertools.product(*resolutions) if anaphors else [()]:
            literal_tokens: list[tuple[Literal, Token]] = []
            equality_tokens: list[tuple[TypedEquality, Token]] = []
            for slot in slots:
                literal_tokens.extend(slot.literals)
                equality_tokens.extend(slot.equalities)
            for slot, chosen in zip(anaphors, resolution):
                if chosen is not None:
                    equality_tokens.append(
                        (TypedEquality(slot.variable, chosen), slot.chunk.head)
                    )

            main = Literal(
                _atom(predicate, {role: slot.filler for slot, role in zip(slots, combination)}),
                polarity,
            )
            query: TruthIntent | FillerIntent | None
            if target is not None:
                query = FillerIntent(main, target)
            elif clause.question is not None:
                query = TruthIntent(main)
            else:
                query = None
                literal_tokens.append((main, clause.predicate))

            literals = tuple(item for item, _ in literal_tokens)
            equalities = tuple(item for item, _ in equality_tokens)
            graph = MeaningGraph(
                literals,
                equalities,
                _local_variables(
                    literals, equalities, main if query is not None else None, target
                ),
                query,
            )
            readings.append(
                _Reading(
                    graph,
                    weight,
                    tuple(literal_tokens),
                    tuple(equality_tokens),
                    clause.predicate,
                )
            )
    return tuple(readings)


def _spans_for(reading: _Reading) -> tuple[SourceSpan, ...]:
    """Ground every canonical graph element in the token that produced it."""
    graph = reading.graph
    spans: list[SourceSpan] = []
    for index, item in enumerate(graph.literals):
        token = next((token for value, token in reading.literal_tokens if value == item), None)
        if token is None:
            raise StructureError("a canonical literal lost its source token")
        spans.append(_span(MeaningElementKind.LITERAL, index, token))
    for index, item in enumerate(graph.equalities):
        token = next(
            (
                token
                for value, token in reading.equality_tokens
                if (value.left, value.right) in ((item.left, item.right), (item.right, item.left))
            ),
            None,
        )
        if token is None:
            raise StructureError("a canonical equality lost its source token")
        spans.append(_span(MeaningElementKind.EQUALITY, index, token))
    if graph.query is not None:
        spans.append(_span(MeaningElementKind.QUERY, 0, reading.query_token))
    return tuple(
        sorted(
            spans,
            key=lambda item: (
                item.element.kind.value,
                item.element.index,
                item.utterance_index,
                item.start,
                item.end,
            ),
        )
    )


def _span(kind: MeaningElementKind, index: int, token: Token) -> SourceSpan:
    return SourceSpan(MeaningElementRef(kind, index), 0, token.start, token.end)


def _diagnostics(
    slots: tuple[_Slot, ...], assignments: tuple[tuple[str, ...], ...], truncated: bool
) -> tuple[DiagnosticCode, ...]:
    anaphors = tuple(slot for slot in slots if slot.is_anaphor)
    codes: set[DiagnosticCode] = set()
    if len(assignments) > 1:
        codes.add(DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE)
    if any(len(slot.antecedents) > 1 for slot in anaphors):
        codes.add(DiagnosticCode.AMBIGUOUS_REFERENCE)
    if any(not slot.antecedents for slot in anaphors):
        codes.add(DiagnosticCode.UNRESOLVED_REFERENCE)
    if truncated:
        codes.add(DiagnosticCode.TRUNCATED_NBEST)
    return tuple(sorted(codes, key=lambda item: item.value))


def enumerate_candidates(utterance: str) -> MeaningCandidateSet:
    """Enumerate at most four typed candidates for one Japanese utterance."""
    clause = parse(segment(utterance))
    predicate, _ = predicate_of(clause.predicate)
    slots = _build_slots(clause)
    assignments = _assignments(tuple(slot.chunk for slot in slots), predicate)
    if not assignments:
        raise StructureError("no injective role assignment fills every required role")

    best: dict[bytes, _Reading] = {}
    for reading in _readings(clause, slots, assignments):
        key = graph_canonical_bytes(reading.graph)
        previous = best.get(key)
        if previous is None or reading.weight > previous.weight:
            best[key] = reading
    ordered = sorted(best.items(), key=lambda item: (-item[1].weight, item[0]))
    truncated = len(ordered) > REQUESTED_K
    ordered = ordered[:REQUESTED_K]

    diagnostics = _diagnostics(slots, assignments, truncated)
    total = sum(reading.weight for _, reading in ordered)
    candidates = tuple(
        MeaningCandidate(
            reading.graph,
            math.log(reading.weight / total),
            _spans_for(reading),
            _unresolved(reading.graph),
            diagnostics,
        )
        for _, reading in ordered
    )
    return MeaningCandidateSet((utterance,), REQUESTED_K, candidates)
