"""The fixed M3-C metrics and their pinned denominators.

Every ratio here compares two independently produced structures: the corpus
gold, whose roles come from the generator's spec table, and the enumerator's
candidates, which are derived from particles and signatures alone. A control
digest per row names a structurally adjacent graph that must never be produced,
so a metric cannot be satisfied by a system that has collapsed a directed role
pair or a polarity.
"""

from __future__ import annotations

from dataclasses import dataclass

from kotowake.v3.semantics import (
    BoundaryRoute,
    DiagnosticCode,
    FillerIntent,
    MeaningCandidateSet,
    TruthIntent,
    candidate_set_from_bytes,
    candidate_set_to_bytes,
    meaning_graph_sha256,
)

from kotowake.v3.japanese.corpus import (
    ONE_READING,
    TWO_READINGS_RANKED,
    TWO_READINGS_TIED,
    UNRESOLVED_REFERENCE,
    normalize_input,
)
from kotowake.v3.japanese.enumeration import enumerate_candidates
from kotowake.v3.japanese.segmentation import JapaneseEnumerationError


@dataclass(frozen=True, slots=True)
class Ratio:
    """One metric and the denominator the card pinned for it."""

    numerator: int
    denominator: int

    @property
    def value(self) -> float:
        if self.denominator == 0:
            return 0.0
        return self.numerator / self.denominator

    @property
    def is_perfect(self) -> bool:
        return self.denominator > 0 and self.numerator == self.denominator

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator} ({100.0 * self.value:.1f}%)"


@dataclass(frozen=True, slots=True)
class SplitOverlap:
    """Cross-split leakage counts; every one of them must be zero."""

    normalized_input: int
    root_example_id: int
    semantic_family_id: int

    @property
    def is_clean(self) -> bool:
        return (
            self.normalized_input == 0
            and self.root_example_id == 0
            and self.semantic_family_id == 0
        )


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Every gate the M3-C card requires before M3-D may open."""

    generation_success: Ratio
    candidate_validity: Ratio
    element_grounding: Ratio
    oracle_at_k: Ratio
    role_swap_separation: Ratio
    permutation_match: Ratio
    negation_polarity: Ratio
    ordered_path_preservation: Ratio
    anaphora_outcome: Ratio
    expected_outcome: Ratio
    split_overlap: SplitOverlap
    failures: tuple[str, ...]

    @property
    def gates_pass(self) -> bool:
        return (
            all(
                ratio.is_perfect
                for ratio in (
                    self.generation_success,
                    self.candidate_validity,
                    self.element_grounding,
                    self.oracle_at_k,
                    self.role_swap_separation,
                    self.permutation_match,
                    self.negation_polarity,
                    self.ordered_path_preservation,
                    self.anaphora_outcome,
                    self.expected_outcome,
                )
            )
            and self.split_overlap.is_clean
        )

    def as_lines(self) -> tuple[str, ...]:
        return (
            f"generation success                {self.generation_success}",
            f"candidate validity                {self.candidate_validity}",
            f"element grounding                 {self.element_grounding}",
            f"oracle@4                          {self.oracle_at_k}",
            f"role-swap separation              {self.role_swap_separation}",
            f"particle-preserving permutation   {self.permutation_match}",
            f"negation polarity                 {self.negation_polarity}",
            f"ordered-path preservation         {self.ordered_path_preservation}",
            f"ambiguous local anaphora          {self.anaphora_outcome}",
            f"expected outcome                  {self.expected_outcome}",
            f"dev split overlap                 {self.split_overlap}",
        )


def _gold_digests(row: dict[str, object]) -> tuple[str, ...]:
    return tuple(
        str(item["meaning_graph_sha256"]) for item in row["accepted_gold_graphs"]  # type: ignore[index]
    )


def _returned_digests(result: MeaningCandidateSet) -> tuple[str, ...]:
    return tuple(meaning_graph_sha256(item.graph) for item in result.candidates)


def _element_counts(result: MeaningCandidateSet) -> tuple[int, int]:
    total = 0
    grounded = 0
    for candidate in result.candidates:
        graph = candidate.graph
        elements = [("literal", index) for index in range(len(graph.literals))]
        elements += [("equality", index) for index in range(len(graph.equalities))]
        if graph.query is not None:
            elements.append(("query", 0))
        covered: set[tuple[str, int]] = set()
        for span in candidate.source_spans:
            utterance = result.utterances[span.utterance_index]
            if span.end <= len(utterance) and utterance[span.start : span.end].strip():
                covered.add((span.element.kind.value, span.element.index))
        total += len(elements)
        grounded += len([item for item in elements if item in covered])
    return total, grounded


def _outcome_holds(row: dict[str, object], result: MeaningCandidateSet) -> bool:
    expected = str(row["expected_outcome"])
    if expected == ONE_READING:
        return len(result.candidates) == 1 and result.route is BoundaryRoute.READY
    if expected == TWO_READINGS_RANKED:
        return (
            len(result.candidates) == 2
            and result.best_candidate is not None
            and result.route is BoundaryRoute.CLARIFICATION
        )
    if expected == TWO_READINGS_TIED:
        return (
            len(result.candidates) == 2
            and result.best_candidate is None
            and result.route is BoundaryRoute.CLARIFICATION
        )
    if expected == UNRESOLVED_REFERENCE:
        return (
            result.route is BoundaryRoute.CLARIFICATION
            and any(item.unresolved_variables for item in result.candidates)
            and all(
                DiagnosticCode.UNRESOLVED_REFERENCE in item.diagnostics
                for item in result.candidates
            )
        )
    return False


def _query_kind(result: MeaningCandidateSet) -> str:
    kinds = set()
    for candidate in result.candidates:
        query = candidate.graph.query
        if isinstance(query, FillerIntent):
            kinds.add("filler")
        elif isinstance(query, TruthIntent):
            kinds.add("truth")
        else:
            kinds.add("none")
    return "|".join(sorted(kinds))


def evaluate(rows: tuple[dict[str, object], ...]) -> EvaluationReport:
    """Run the enumerator over every row and measure the pinned gates."""
    generated = 0
    valid_candidates = 0
    attempted_candidates = 0
    elements_total = 0
    elements_grounded = 0
    oracle_hits = 0
    outcome_hits = 0
    failures: list[str] = []

    swap_total = swap_hits = 0
    negation_total = negation_hits = 0
    path_total = path_hits = 0
    anaphora_total = anaphora_hits = 0
    permutation: dict[str, set[str]] = {}
    permutation_rows: dict[str, int] = {}

    for row in rows:
        example = str(row["example_id"])
        utterance = str(row["utterances"][0])  # type: ignore[index]
        try:
            result = enumerate_candidates(utterance)
        except JapaneseEnumerationError as error:
            failures.append(f"{example}: generation failed: {type(error).__name__}: {error}")
            continue
        generated += 1

        attempted_candidates += len(result.candidates)
        restored = candidate_set_from_bytes(candidate_set_to_bytes(result))
        for produced, round_tripped in zip(result.candidates, restored.candidates):
            if produced == round_tripped and meaning_graph_sha256(
                produced.graph
            ) == meaning_graph_sha256(round_tripped.graph):
                valid_candidates += 1
            else:
                failures.append(f"{example}: a candidate did not survive revalidation")

        total, grounded = _element_counts(result)
        elements_total += total
        elements_grounded += grounded
        if grounded != total:
            failures.append(f"{example}: {total - grounded} graph elements are ungrounded")

        gold = _gold_digests(row)
        returned = set(_returned_digests(result))
        if returned & set(gold):
            oracle_hits += 1
        else:
            failures.append(f"{example}: no accepted gold graph is reachable")

        if _outcome_holds(row, result):
            outcome_hits += 1
        else:
            failures.append(
                f"{example}: expected {row['expected_outcome']} but got "
                f"{len(result.candidates)} candidates on route {result.route.value}"
            )

        phenomenon = str(row["phenomenon"])
        control = row.get("control_graph_sha256")
        if phenomenon == "role_swap":
            swap_total += 1
            if set(gold) <= returned and control not in returned:
                swap_hits += 1
            else:
                failures.append(f"{example}: role-swap separation failed")
        elif phenomenon == "negation":
            negation_total += 1
            if set(gold) <= returned and control not in returned:
                negation_hits += 1
            else:
                failures.append(f"{example}: negation polarity separation failed")
        elif phenomenon in ("possession_path", "relative_clause"):
            path_total += 1
            if set(gold) <= returned and control not in returned:
                path_hits += 1
            else:
                failures.append(f"{example}: ordered-path preservation failed")
        elif phenomenon in ("anaphora_unresolved", "anaphora_multiple"):
            anaphora_total += 1
            if set(gold) <= returned and _outcome_holds(row, result):
                anaphora_hits += 1
            else:
                failures.append(f"{example}: ambiguous local anaphora outcome failed")
        elif phenomenon == "particle_permutation":
            root = str(row["root_example_id"])
            permutation.setdefault(root, set()).update(returned & set(gold))
            permutation_rows[root] = permutation_rows.get(root, 0) + 1
        elif phenomenon in ("particle_ambiguity", "topic_ambiguity"):
            if not set(gold) <= returned:
                failures.append(f"{example}: an accepted ambiguous reading is unreachable")
        elif phenomenon in ("truth_query", "filler_query"):
            expected_kind = "truth" if phenomenon == "truth_query" else "filler"
            if _query_kind(result) != expected_kind:
                failures.append(f"{example}: expected a {expected_kind} query intent")

    permutation_total = len(permutation)
    permutation_hits = 0
    for root, digests in permutation.items():
        if len(digests) == 1 and permutation_rows[root] > 1:
            permutation_hits += 1
        else:
            failures.append(f"{root}: permutation variants did not share one graph")

    return EvaluationReport(
        generation_success=Ratio(generated, len(rows)),
        candidate_validity=Ratio(valid_candidates, attempted_candidates),
        element_grounding=Ratio(elements_grounded, elements_total),
        oracle_at_k=Ratio(oracle_hits, len(rows)),
        role_swap_separation=Ratio(swap_hits, swap_total),
        permutation_match=Ratio(permutation_hits, permutation_total),
        negation_polarity=Ratio(negation_hits, negation_total),
        ordered_path_preservation=Ratio(path_hits, path_total),
        anaphora_outcome=Ratio(anaphora_hits, anaphora_total),
        expected_outcome=Ratio(outcome_hits, len(rows)),
        split_overlap=split_overlap(rows),
        failures=tuple(failures),
    )


def split_overlap(rows: tuple[dict[str, object], ...]) -> SplitOverlap:
    """Cross-split leakage of normalized input, root, and semantic family."""
    buckets: dict[str, dict[str, set[str]]] = {}
    for row in rows:
        split = str(row["split"])
        bucket = buckets.setdefault(split, {"input": set(), "root": set(), "family": set()})
        bucket["input"].add(normalize_input(str(row["utterances"][0])))  # type: ignore[index]
        bucket["root"].add(str(row["root_example_id"]))
        bucket["family"].add(str(row["semantic_family_id"]))

    counts = {"input": 0, "root": 0, "family": 0}
    names = sorted(buckets)
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            for key in counts:
                counts[key] += len(buckets[names[left]][key] & buckets[names[right]][key])
    return SplitOverlap(counts["input"], counts["root"], counts["family"])


def evaluate_split(rows: tuple[dict[str, object], ...], split: str) -> EvaluationReport:
    """The same gates restricted to one split."""
    return evaluate(tuple(row for row in rows if row["split"] == split))
