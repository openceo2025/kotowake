"""Ranking invariants, feature behaviour, and mechanism recovery for M3-D.

Ranking quality is deliberately not measured here. On the committed M3-C corpus
every reachable candidate is an accepted reading, so a ranker can be neither
right nor wrong; a test below pins that fact so it cannot drift unnoticed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kotowake.v3.semantics import MeaningCandidateSet, meaning_graph_sha256

from kotowake.v3.japanese.corpus import load_rows
from kotowake.v3.japanese.enumeration import enumerate_candidates
from kotowake.v3.japanese.ranking import (
    RankingError,
    RankingModel,
    TrainingExample,
    align,
    discriminative_rows,
    extract_features,
    main_literal,
    rank,
    train,
)

FIXTURES = Path(__file__).parent / "fixtures" / "m3c"

TRAINING_UTTERANCES = (
    "太郎は本は読んだ",
    "花子は資料は読んだ",
    "次郎は部品は買った",
    "太郎は車は買った",
)
HELD_OUT_UTTERANCES = ("次郎は鍵は読んだ", "花子は本は買った")


def features_of(utterance: str, index: int = 0) -> dict[tuple[str, ...], int]:
    result = enumerate_candidates(utterance)
    return dict(extract_features(utterance, result.candidates[index]))


def subject_first_index(utterance: str) -> tuple[MeaningCandidateSet, int]:
    """The reading whose first surface chunk fills 主体.

    This is one explicitly stated order rule, used only to give the perceptron a
    learnable target. It is not a claim about Japanese ranking competence.
    """
    result = enumerate_candidates(utterance)
    for index, candidate in enumerate(result.candidates):
        if align(utterance, candidate)["主体"] == 0:
            return result, index
    raise AssertionError(f"no subject-first reading for {utterance}")


def training_set(utterances: tuple[str, ...]) -> tuple[TrainingExample, ...]:
    examples = []
    for utterance in utterances:
        candidates, index = subject_first_index(utterance)
        examples.append(TrainingExample(candidates, (index,)))
    return tuple(examples)


def test_ranking_never_changes_the_candidate_set() -> None:
    result = enumerate_candidates("太郎が花子に本を渡した")
    before = result
    ranked = rank(result, RankingModel())
    assert result == before
    assert [item.candidate for item in ranked.scored] == list(result.candidates)
    for scored, original in zip(ranked.scored, result.candidates):
        assert scored.candidate is original
        assert scored.candidate.log_probability == original.log_probability


def test_ranking_rejects_wrong_argument_types() -> None:
    result = enumerate_candidates("太郎が本を読んだ")
    with pytest.raises(TypeError):
        rank(result.candidates[0], RankingModel())
    with pytest.raises(TypeError):
        rank(result, {})
    with pytest.raises(RankingError):
        rank(MeaningCandidateSet(("太郎が本を読んだ", "本"), 4, result.candidates), RankingModel())


def test_an_empty_model_leaves_an_ambiguous_pair_tied() -> None:
    ranked = rank(enumerate_candidates("太郎は本は読んだ"), RankingModel())
    assert len(ranked.scored) == 2
    assert all(item.score == 0.0 for item in ranked.scored)
    assert ranked.best is None
    assert ranked.is_tied


def test_a_single_candidate_is_its_own_best() -> None:
    ranked = rank(enumerate_candidates("太郎が花子に本を渡した"), RankingModel())
    assert len(ranked.scored) == 1
    assert ranked.best is ranked.scored[0]
    assert not ranked.is_tied


def test_model_rejects_duplicate_or_unsorted_weights() -> None:
    with pytest.raises(RankingError):
        RankingModel(((("a",), 1.0), (("a",), 2.0)))
    with pytest.raises(RankingError):
        RankingModel(((("b",), 1.0), (("a",), 2.0)))
    with pytest.raises(TypeError):
        RankingModel([(("a",), 1.0)])
    model = RankingModel(((("a",), 1.5),))
    assert model.weight(("a",)) == 1.5
    assert model.weight(("missing",)) == 0.0


def test_word_order_is_the_feature_that_separates_a_topic_pair() -> None:
    result = enumerate_candidates("太郎は本は読んだ")
    first = dict(extract_features("太郎は本は読んだ", result.candidates[0]))
    second = dict(extract_features("太郎は本は読んだ", result.candidates[1]))
    assert first != second
    order_first = {key for key in first if key[0] == "order"}
    order_second = {key for key in second if key[0] == "order"}
    assert order_first != order_second
    assert order_first | order_second == {
        ("order", "読む", "主体", "対象"),
        ("order", "読む", "対象", "主体"),
    }
    particles_first = {key for key in first if key[0] == "particle"}
    assert particles_first == {key for key in second if key[0] == "particle"}


def test_scrambling_keeps_particle_features_and_moves_order_features() -> None:
    straight = features_of("太郎が花子に本を渡した")
    scrambled = features_of("本を太郎が花子に渡した")
    assert {key for key in straight if key[0] == "particle"} == {
        key for key in scrambled if key[0] == "particle"
    }
    assert {key for key in straight if key[0] == "order"} != {
        key for key in scrambled if key[0] == "order"
    }


def test_polarity_and_query_features_are_recorded() -> None:
    assert ("polarity", "positive") in features_of("太郎が本を読んだ")
    assert ("polarity", "negative") in features_of("太郎が本を読まなかった")
    assert ("query", "none") in features_of("太郎が本を読んだ")
    assert ("query", "truth") in features_of("太郎が本を読んだか")
    assert ("query", "filler") in features_of("誰が本を読んだか")


def test_alignment_maps_every_role_to_a_distinct_chunk() -> None:
    result = enumerate_candidates("次郎が太郎の本を花子に渡した")
    alignment = align("次郎が太郎の本を花子に渡した", result.candidates[0])
    assert set(alignment) == {"主体", "相手", "対象"}
    assert len(set(alignment.values())) == 3
    assert alignment["主体"] == 0


def test_alignment_fails_closed_on_a_foreign_candidate() -> None:
    foreign = enumerate_candidates("太郎が本を読んだ").candidates[0]
    with pytest.raises(RankingError):
        align("花子が資料を買った", foreign)


def test_main_literal_prefers_the_query_and_falls_back_to_the_clause() -> None:
    question = enumerate_candidates("太郎が本を読んだか").candidates[0]
    assert main_literal(question, "読む") is question.graph.query.literal
    statement = enumerate_candidates("太郎が本を読んだ").candidates[0]
    assert main_literal(statement, "読む") in statement.graph.literals
    with pytest.raises(RankingError):
        main_literal(statement, "買う")


def test_training_is_reproducible_bit_for_bit() -> None:
    examples = training_set(TRAINING_UTTERANCES)
    first = train(examples)
    second = train(examples)
    assert first == second
    assert first.weights


def test_training_rejects_malformed_input() -> None:
    examples = training_set(TRAINING_UTTERANCES[:1])
    with pytest.raises(TypeError):
        train(list(examples))
    with pytest.raises(RankingError):
        train(examples, epochs=0)
    candidates = examples[0].candidates
    with pytest.raises(RankingError):
        TrainingExample(candidates, ())
    with pytest.raises(RankingError):
        TrainingExample(candidates, (0, 0))
    with pytest.raises(RankingError):
        TrainingExample(candidates, (99,))
    with pytest.raises(TypeError):
        TrainingExample(candidates.candidates[0], (0,))


def test_the_mechanism_recovers_the_stated_order_rule_on_held_out_examples() -> None:
    model = train(training_set(TRAINING_UTTERANCES))
    recovered = 0
    for utterance in HELD_OUT_UTTERANCES:
        candidates, preferred = subject_first_index(utterance)
        ranked = rank(candidates, model)
        best = ranked.best
        assert best is not None
        expected = candidates.candidates[preferred]
        if meaning_graph_sha256(best.candidate.graph) == meaning_graph_sha256(expected.graph):
            recovered += 1
    assert recovered == len(HELD_OUT_UTTERANCES)


def test_the_learned_preference_generalizes_across_opaque_constants() -> None:
    model = train(training_set(TRAINING_UTTERANCES))
    for feature, _ in model.weights:
        assert feature[0] in ("particle", "order", "polarity", "query")
        assert "太郎" not in feature
        assert "本" not in feature
    assert model.weight(("order", "読む", "主体", "対象")) > model.weight(
        ("order", "読む", "対象", "主体")
    )


def test_ranking_does_not_touch_parser_probability() -> None:
    model = train(training_set(TRAINING_UTTERANCES))
    result = enumerate_candidates("太郎は本は読んだ")
    ranked = rank(result, model)
    assert ranked.best is not None
    assert [item.candidate.log_probability for item in ranked.scored] == [
        candidate.log_probability
        for candidate in sorted(
            result.candidates,
            key=lambda item: [
                scored.candidate for scored in ranked.scored
            ].index(item),
        )
    ]
    assert {item.candidate for item in ranked.scored} == set(result.candidates)


def test_the_committed_corpus_still_offers_no_ranking_signal() -> None:
    rows = load_rows((FIXTURES / "examples.jsonl").read_bytes())
    reachable = {
        str(row["example_id"]): tuple(
            meaning_graph_sha256(item.graph)
            for item in enumerate_candidates(str(row["utterances"][0])).candidates
        )
        for row in rows
    }
    assert discriminative_rows(rows, reachable) == 0, (
        "The corpus now contains rows where a ranker can be wrong. "
        "Revisit docs/v3/tasks/V3-M3D.md before publishing any ranking number."
    )
