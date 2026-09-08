"""Bounded enumeration semantics for M3-C.

Every expectation here is a phenomenon the card pinned before the enumerator
existed: what a particle may propose, what word order may not decide, and which
ambiguity must be reported rather than guessed away.
"""

from __future__ import annotations

import pytest

from kotowake.v3.core.types import Polarity

from kotowake.v3.semantics import (
    BoundaryRoute,
    ClarificationReason,
    DiagnosticCode,
    FillerIntent,
    MeaningCandidateSet,
    MeaningElementKind,
    TruthIntent,
    candidate_set_from_bytes,
    candidate_set_to_bytes,
    meaning_graph_sha256,
)

from kotowake.v3.japanese import REQUESTED_K, StructureError, enumerate_candidates, segment
from kotowake.v3.japanese.enumeration import Possession, RelativeClause, parse


def digests(utterance: str) -> list[str]:
    return [meaning_graph_sha256(item.graph) for item in enumerate_candidates(utterance).candidates]


def only(utterance: str):
    result = enumerate_candidates(utterance)
    assert len(result.candidates) == 1
    return result.candidates[0]


def literal_named(graph, predicate: str):
    for item in graph.literals:
        if item.atom.signature.id.value == predicate:
            return item
    raise AssertionError(f"no {predicate} literal in graph")


def bindings_of(literal) -> dict[str, str]:
    return {binding.role.value: binding.term.id.value for binding in literal.atom.bindings}


def test_result_is_always_a_validated_candidate_set_at_k_four() -> None:
    result = enumerate_candidates("太郎が花子に本を渡した")
    assert isinstance(result, MeaningCandidateSet)
    assert result.requested_k == REQUESTED_K == 4
    assert result.utterances == ("太郎が花子に本を渡した",)
    assert 1 <= len(result.candidates) <= REQUESTED_K


def test_particle_preserving_permutations_share_one_graph() -> None:
    variants = (
        "太郎が花子に本を渡した",
        "本を太郎が花子に渡した",
        "花子に本を太郎が渡した",
        "本を花子に太郎が渡した",
    )
    produced = {digests(item)[0] for item in variants}
    assert len(produced) == 1
    assert bindings_of(literal_named(only(variants[0]).graph, "渡す")) == {
        "主体": "太郎",
        "相手": "花子",
        "対象": "本",
    }


def test_swapping_case_particles_changes_the_graph() -> None:
    straight = digests("太郎が花子に本を渡した")[0]
    swapped = digests("花子が太郎に本を渡した")[0]
    assert straight != swapped
    assert bindings_of(literal_named(only("花子が太郎に本を渡した").graph, "渡す")) == {
        "主体": "花子",
        "相手": "太郎",
        "対象": "本",
    }


def test_negation_changes_polarity_and_nothing_else() -> None:
    positive = only("太郎が花子に本を渡した").graph
    negative = only("太郎が花子に本を渡さなかった").graph
    assert literal_named(positive, "渡す").polarity is Polarity.POSITIVE
    assert literal_named(negative, "渡す").polarity is Polarity.NEGATIVE
    assert bindings_of(literal_named(positive, "渡す")) == bindings_of(literal_named(negative, "渡す"))
    assert meaning_graph_sha256(positive) != meaning_graph_sha256(negative)


def test_possession_path_stays_ordered_with_one_local_join_variable() -> None:
    candidate = only("次郎が太郎の本を花子に渡した")
    graph = candidate.graph
    possession = bindings_of(literal_named(graph, "所有"))
    assert possession["所有者"] == "太郎"
    assert possession["所有物"] == graph.local_variables[0].id.value
    assert len(graph.local_variables) == 1
    assert len(graph.equalities) == 1
    equality = graph.equalities[0]
    assert {equality.left.id.value, equality.right.id.value} == {"本", graph.local_variables[0].id.value}
    assert bindings_of(literal_named(graph, "渡す"))["対象"] == graph.local_variables[0].id.value
    assert candidate.unresolved_variables == ()
    assert meaning_graph_sha256(graph) != digests("次郎が花子の本を太郎に渡した")[0]


def test_relative_clause_uses_nearest_first_minimal_attachment() -> None:
    candidate = only("次郎は太郎が点検した部品を花子に渡した")
    graph = candidate.graph
    join = graph.local_variables[0].id.value
    assert bindings_of(literal_named(graph, "点検する")) == {"主体": "太郎", "対象": join}
    outer = bindings_of(literal_named(graph, "渡す"))
    assert outer == {"主体": "次郎", "相手": "花子", "対象": join}
    assert {graph.equalities[0].left.id.value, graph.equalities[0].right.id.value} == {"部品", join}


def test_relative_clause_role_pair_is_directed() -> None:
    clause = parse(segment("次郎は太郎が点検した部品を花子に渡した"))
    modifier = clause.chunks[1].modifier
    assert isinstance(modifier, RelativeClause)
    assert len(modifier.chunks) == 1
    assert modifier.chunks[0].head.surface == "太郎"
    assert clause.chunks[0].head.surface == "次郎"


def test_possession_is_parsed_as_a_modifier_not_a_chunk() -> None:
    clause = parse(segment("次郎が太郎の本を花子に渡した"))
    modifier = clause.chunks[1].modifier
    assert isinstance(modifier, Possession)
    assert modifier.owner.surface == "太郎"
    assert clause.chunks[1].head.surface == "本"


def test_signature_filtering_resolves_ni_when_only_one_role_fits() -> None:
    assert digests("太郎が東京に行った") == digests("太郎が東京へ行った")
    assert len(digests("太郎が会社に本を置いた")) == 1
    assert bindings_of(literal_named(only("太郎が会社に本を置いた").graph, "置く"))["場所"] == "会社"


def test_an_ambiguous_particle_yields_two_candidates_and_a_diagnostic() -> None:
    result = enumerate_candidates("太郎が会社に資料を送った")
    assert len(result.candidates) == 2
    roles = {bindings_of(literal_named(item.graph, "送る")).get("相手") for item in result.candidates}
    assert roles == {"会社", None}
    for candidate in result.candidates:
        assert DiagnosticCode.AMBIGUOUS_PARTICLE_ROLE in candidate.diagnostics
    assert result.route is BoundaryRoute.CLARIFICATION
    assert ClarificationReason.AMBIGUOUS_PARTICLE_ROLE in result.clarification_reasons
    assert result.best_candidate is result.candidates[0]


def test_topic_ambiguity_yields_an_exact_tie_with_no_best_candidate() -> None:
    result = enumerate_candidates("太郎は本は読んだ")
    assert len(result.candidates) == 2
    assert result.best_candidate is None
    assert result.route is BoundaryRoute.CLARIFICATION
    assert set(result.clarification_reasons) == {
        ClarificationReason.AMBIGUOUS_PARTICLE_ROLE,
        ClarificationReason.EXACT_TOP_TIE,
    }
    readings = {
        (bindings_of(literal_named(item.graph, "読む"))["主体"],
         bindings_of(literal_named(item.graph, "読む"))["対象"])
        for item in result.candidates
    }
    assert readings == {("太郎", "本"), ("本", "太郎")}


def test_a_trailing_question_marker_yields_a_truth_intent() -> None:
    candidate = only("太郎が本を読んだか")
    assert isinstance(candidate.graph.query, TruthIntent)
    assert candidate.graph.literals == ()
    assert bindings_of(candidate.graph.query.literal) == {"主体": "太郎", "対象": "本"}


def test_an_interrogative_yields_a_filler_intent_and_outranks_the_question_marker() -> None:
    subject = only("誰が本を読んだか")
    assert isinstance(subject.graph.query, FillerIntent)
    target = subject.graph.query.target
    assert bindings_of(subject.graph.query.literal)["主体"] == target.id.value
    assert subject.unresolved_variables == ()

    theme = only("太郎が何を読んだか")
    assert isinstance(theme.graph.query, FillerIntent)
    assert bindings_of(theme.graph.query.literal)["対象"] == theme.graph.query.target.id.value


def test_a_statement_keeps_its_main_literal_and_a_question_does_not() -> None:
    statement = only("太郎が本を読んだ")
    assert statement.graph.query is None
    assert len(statement.graph.literals) == 1
    question = only("太郎が本を読んだか")
    assert question.graph.query is not None
    assert question.graph.literals == ()


def test_an_anaphor_without_an_antecedent_stays_unresolved() -> None:
    candidate = only("誰がそれを読んだか")
    assert len(candidate.unresolved_variables) == 1
    assert DiagnosticCode.UNRESOLVED_REFERENCE in candidate.diagnostics
    assert candidate.graph.equalities == ()
    result = enumerate_candidates("誰がそれを読んだか")
    assert result.route is BoundaryRoute.CLARIFICATION
    assert ClarificationReason.UNRESOLVED_REFERENCE in result.clarification_reasons


def test_an_anaphor_with_two_antecedents_yields_one_candidate_each() -> None:
    result = enumerate_candidates("太郎が花子にそれを渡した")
    assert len(result.candidates) == 2
    resolved = set()
    for candidate in result.candidates:
        assert DiagnosticCode.AMBIGUOUS_REFERENCE in candidate.diagnostics
        assert candidate.unresolved_variables == ()
        equality = candidate.graph.equalities[0]
        resolved.update({equality.left.id.value, equality.right.id.value} - {"v0"})
    assert resolved == {"太郎", "花子"}
    assert result.best_candidate is None
    assert ClarificationReason.AMBIGUOUS_REFERENCE in result.clarification_reasons


def test_an_anaphor_with_exactly_one_antecedent_resolves_without_a_diagnostic() -> None:
    candidate = only("太郎がそれを読んだ")
    assert candidate.diagnostics == ()
    assert candidate.unresolved_variables == ()
    equality = candidate.graph.equalities[0]
    assert {equality.left.id.value, equality.right.id.value} == {"太郎", "v0"}
    assert enumerate_candidates("太郎がそれを読んだ").route is BoundaryRoute.READY


def test_an_over_full_enumeration_truncates_and_says_so() -> None:
    result = enumerate_candidates("太郎が花子に会社にそれを送った")
    assert len(result.candidates) == REQUESTED_K
    for candidate in result.candidates:
        assert DiagnosticCode.TRUNCATED_NBEST in candidate.diagnostics
    assert result.route is BoundaryRoute.INCOMPLETE_SEARCH
    assert result.clarification_reasons == (ClarificationReason.TRUNCATED_NBEST,)


def test_every_graph_element_is_grounded_in_a_real_token_span() -> None:
    utterance = "次郎が太郎の本を花子に渡した"
    candidate = only(utterance)
    elements = {(MeaningElementKind.LITERAL, index) for index in range(len(candidate.graph.literals))}
    elements |= {(MeaningElementKind.EQUALITY, index) for index in range(len(candidate.graph.equalities))}
    covered = {(span.element.kind, span.element.index) for span in candidate.source_spans}
    assert covered == elements
    for span in candidate.source_spans:
        assert span.utterance_index == 0
        assert utterance[span.start : span.end].strip()


def test_candidate_sets_round_trip_through_canonical_bytes() -> None:
    for utterance in (
        "次郎は太郎が点検した部品を花子に渡した",
        "太郎が会社に資料を送った",
        "誰がそれを読んだか",
    ):
        result = enumerate_candidates(utterance)
        data = candidate_set_to_bytes(result)
        assert candidate_set_from_bytes(data) == result


@pytest.mark.parametrize(
    "utterance",
    [
        "本を渡した",
        "太郎が花子に本を",
        "太郎花子に本を渡した",
        "太郎が本を東京へ読んだ",
        "誰が何を読んだか",
    ],
)
def test_structurally_impossible_utterances_fail_closed(utterance: str) -> None:
    with pytest.raises(StructureError):
        enumerate_candidates(utterance)
