"""Deterministic ranking over already valid meaning candidates.

The ranker reads a validated ``MeaningCandidateSet`` and returns scores beside
it. It never constructs, mutates, revalidates, or invalidates a candidate; it
never touches ``log_probability``; and a score is an ordering signal only, never
a probability, evidence, a truth value, or permission to answer.

Word order is the reason this is a separate unit. The enumerator must ignore it,
or a scrambled sentence would not reach one graph. A ranker may use it as a soft
preference, and nothing else in the pipeline may treat it as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

from kotowake.v3.core.types import ConstantRef, Literal, VariableRef

from kotowake.v3.semantics import (
    FillerIntent,
    MeaningCandidate,
    MeaningCandidateSet,
    TruthIntent,
)
from kotowake.v3.semantics.serialization import graph_canonical_bytes

from kotowake.v3.japanese.enumeration import Chunk, parse
from kotowake.v3.japanese.segmentation import TokenKind, predicate_of, segment

Feature = tuple[str, ...]
FeatureCounts = tuple[tuple[Feature, int], ...]

DEFAULT_EPOCHS = 12


class RankingError(ValueError):
    """Raised when a candidate cannot be aligned to the utterance it came from."""


@dataclass(frozen=True, slots=True)
class RankingModel:
    """An immutable feature-to-weight mapping produced by training."""

    weights: tuple[tuple[Feature, float], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.weights, tuple):
            raise TypeError("model weights must be a tuple")
        keys = [feature for feature, _ in self.weights]
        if len(set(keys)) != len(keys):
            raise RankingError("a feature may carry only one weight")
        if list(keys) != sorted(keys):
            raise RankingError("model weights must arrive in canonical feature order")

    def weight(self, feature: Feature) -> float:
        for candidate, value in self.weights:
            if candidate == feature:
                return value
        return 0.0

    def score(self, features: FeatureCounts) -> float:
        table = dict(self.weights)
        return sum(table.get(feature, 0.0) * count for feature, count in features)


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    """One candidate and the ordering signal the model gave it."""

    candidate: MeaningCandidate
    score: float


@dataclass(frozen=True, slots=True)
class RankingResult:
    """A ranking beside a candidate set; the set itself is never changed."""

    utterance: str
    scored: tuple[ScoredCandidate, ...]

    @property
    def best(self) -> ScoredCandidate | None:
        """The sole highest-scoring candidate, or ``None`` on an exact tie."""
        if not self.scored:
            return None
        highest = max(item.score for item in self.scored)
        leaders = [item for item in self.scored if item.score == highest]
        return leaders[0] if len(leaders) == 1 else None

    @property
    def is_tied(self) -> bool:
        return len(self.scored) > 1 and self.best is None


def main_literal(candidate: MeaningCandidate, predicate: str) -> Literal:
    """The clause literal a query asks about, or the asserted one."""
    graph = candidate.graph
    if graph.query is not None:
        return graph.query.literal
    for item in graph.literals:
        if item.atom.signature.id.value == predicate:
            return item
    raise RankingError("the candidate has no literal for the clause predicate")


def _variable_positions(chunks: tuple[Chunk, ...]) -> dict[str, int]:
    """Which chunk introduced ``v0``, ``v1``, and so on, in chunk order."""
    positions: dict[str, int] = {}
    counter = 0
    for position, chunk in enumerate(chunks):
        if chunk.modifier is not None or chunk.head.kind in (
            TokenKind.ANAPHOR,
            TokenKind.INTERROGATIVE,
        ):
            positions[f"v{counter}"] = position
            counter += 1
    return positions


def align(utterance: str, candidate: MeaningCandidate) -> dict[str, int]:
    """Map each role of the main literal to the chunk that filled it.

    Constants are matched to the chunk that introduced them through the same
    pinned lexicon the enumerator used in the opposite direction. No preference
    is ever derived from the characters of an identifier.
    """
    clause = parse(segment(utterance))
    predicate, _ = predicate_of(clause.predicate)
    literal = main_literal(candidate, predicate)
    variables = _variable_positions(clause.chunks)

    taken: set[int] = set()
    alignment: dict[str, int] = {}
    for binding in literal.atom.bindings:
        role = binding.role.value
        term = binding.term
        if isinstance(term, VariableRef):
            position = variables.get(term.id.value)
            if position is None:
                raise RankingError("a variable binding matches no chunk")
        elif isinstance(term, ConstantRef):
            position = next(
                (
                    index
                    for index, chunk in enumerate(clause.chunks)
                    if index not in taken
                    and chunk.modifier is None
                    and chunk.head.kind is TokenKind.NOUN
                    and chunk.head.surface == term.id.value
                ),
                None,
            )
            if position is None:
                raise RankingError("a constant binding matches no chunk")
        else:
            raise RankingError("unexpected term in a main literal binding")
        taken.add(position)
        alignment[role] = position
    return alignment


def _query_kind(candidate: MeaningCandidate) -> str:
    query = candidate.graph.query
    if isinstance(query, FillerIntent):
        return "filler"
    if isinstance(query, TruthIntent):
        return "truth"
    return "none"


def extract_features(utterance: str, candidate: MeaningCandidate) -> FeatureCounts:
    """The fixed opaque feature counts of one candidate."""
    clause = parse(segment(utterance))
    predicate, _ = predicate_of(clause.predicate)
    literal = main_literal(candidate, predicate)
    alignment = align(utterance, candidate)

    counts: dict[Feature, int] = {}

    def add(feature: Feature) -> None:
        counts[feature] = counts.get(feature, 0) + 1

    for role, position in alignment.items():
        add(("particle", clause.chunks[position].particle.surface, role))
    roles = sorted(alignment)
    for left in range(len(roles)):
        for right in range(left + 1, len(roles)):
            first, second = roles[left], roles[right]
            if alignment[first] < alignment[second]:
                add(("order", predicate, first, second))
            else:
                add(("order", predicate, second, first))
    add(("polarity", literal.polarity.value))
    add(("query", _query_kind(candidate)))
    return tuple(sorted(counts.items()))


def rank(value: MeaningCandidateSet, model: RankingModel) -> RankingResult:
    """Score every candidate of one set without changing the set."""
    if not isinstance(value, MeaningCandidateSet):
        raise TypeError("value must be MeaningCandidateSet")
    if not isinstance(model, RankingModel):
        raise TypeError("model must be RankingModel")
    if len(value.utterances) != 1:
        raise RankingError("M3-D ranks one utterance at a time")
    utterance = value.utterances[0]
    scored = tuple(
        ScoredCandidate(candidate, model.score(extract_features(utterance, candidate)))
        for candidate in value.candidates
    )
    ordered = sorted(
        scored,
        key=lambda item: (-item.score, graph_canonical_bytes(item.candidate.graph)),
    )
    return RankingResult(utterance, tuple(ordered))


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """One candidate set and the indexes of its preferred candidates."""

    candidates: MeaningCandidateSet
    preferred: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidates, MeaningCandidateSet):
            raise TypeError("training candidates must be MeaningCandidateSet")
        if not isinstance(self.preferred, tuple) or not self.preferred:
            raise RankingError("a training example requires at least one preferred index")
        if len(set(self.preferred)) != len(self.preferred):
            raise RankingError("duplicate preferred index")
        for index in self.preferred:
            if type(index) is not int or not 0 <= index < len(self.candidates.candidates):
                raise RankingError("a preferred index is outside the candidate set")


def _scores(
    utterance: str, candidates: MeaningCandidateSet, weights: dict[Feature, float]
) -> tuple[float, ...]:
    return tuple(
        sum(weights.get(feature, 0.0) * count for feature, count in extract_features(utterance, item))
        for item in candidates.candidates
    )


def train(
    examples: tuple[TrainingExample, ...], epochs: int = DEFAULT_EPOCHS
) -> RankingModel:
    """An averaged margin perceptron with no shuffling and no random seed.

    The update fires whenever the best preferred candidate fails to *strictly*
    outscore every other one, not only when the argmax is wrong. A ranker whose
    preferred candidate merely ties has no best candidate at all, so a rule that
    updated on mistakes alone could never reach the required strict margin.
    """
    if not isinstance(examples, tuple):
        raise TypeError("training examples must be a tuple")
    if type(epochs) is not int or epochs < 1:
        raise RankingError("epochs must be a positive built-in int")

    weights: dict[Feature, float] = {}
    totals: dict[Feature, float] = {}
    steps = 0

    for _ in range(epochs):
        for example in examples:
            utterance = example.candidates.utterances[0]
            scores = _scores(utterance, example.candidates, weights)
            preferred = set(example.preferred)
            others = [index for index in range(len(scores)) if index not in preferred]
            steps += 1
            if others:
                target = max(preferred, key=lambda index: (scores[index], -index))
                rival = max(others, key=lambda index: (scores[index], -index))
                if scores[target] <= scores[rival]:
                    for feature, count in extract_features(
                        utterance, example.candidates.candidates[target]
                    ):
                        weights[feature] = weights.get(feature, 0.0) + count
                    for feature, count in extract_features(
                        utterance, example.candidates.candidates[rival]
                    ):
                        weights[feature] = weights.get(feature, 0.0) - count
            for feature, value in weights.items():
                totals[feature] = totals.get(feature, 0.0) + value

    if steps == 0:
        return RankingModel(())
    averaged = tuple(
        sorted((feature, value / steps) for feature, value in totals.items() if value != 0.0)
    )
    return RankingModel(averaged)


def discriminative_rows(
    rows: tuple[dict[str, object], ...], reachable: dict[str, tuple[str, ...]]
) -> int:
    """Rows whose accepted set is a strict subset of the reachable candidates.

    This is the count that decides whether a ranking score means anything. While
    it is zero, every reachable candidate is an accepted reading and a ranker
    can be neither right nor wrong.
    """
    total = 0
    for row in rows:
        accepted = {
            str(item["meaning_graph_sha256"]) for item in row["accepted_gold_graphs"]  # type: ignore[index]
        }
        produced = set(reachable.get(str(row["example_id"]), ()))
        if produced - accepted:
            total += 1
    return total
