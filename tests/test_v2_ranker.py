import json

from kotowake.v2.dataset import V2Example, dump_jsonl, load_jsonl
from kotowake.v2.ranker import (
    Candidate,
    CandidateSet,
    load_candidate_sets,
    main as ranker_main,
    rank_candidate_set,
)


EXPECTED_JIR = "\n".join(
    [
        "事実 F1: 仕様変更() = 偽",
        "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真",
        "質問 Q1: 納期短縮(可能) = ?",
    ]
)


def test_ranker_selects_content_match_over_higher_model_score():
    candidate_set = CandidateSet(
        "case-1",
        "仕様変更がなければ納期短縮は可能。今回は仕様変更はない。可能か？",
        (
            Candidate(
                "wrong-high-score",
                "質問 Q1: 納期短縮(可能) = ?",
                model_score=100.0,
            ),
            Candidate("exact-low-score", EXPECTED_JIR, model_score=-10.0),
        ),
        EXPECTED_JIR,
    )

    result = rank_candidate_set(candidate_set)

    assert result.best is not None
    assert result.best.candidate_id == "exact-low-score"
    assert result.best.content_match
    assert result.best.logic_result_match


def test_ranker_without_expected_prefers_valid_grounded_candidate():
    candidate_set = CandidateSet(
        "case-1",
        "太郎が出発する。",
        (
            Candidate("invalid", "事実 F1: 出発する(主体=?X) = 真", model_score=100.0),
            Candidate("valid", "事実 F1: 出発する(主体=太郎) = 真", model_score=0.0),
        ),
    )

    result = rank_candidate_set(candidate_set)

    assert result.best is not None
    assert result.best.candidate_id == "valid"
    assert result.best.parse_ok
    assert result.best.valid_ok


def test_load_candidate_sets_groups_flat_rows_and_joins_expected_data(tmp_path):
    data_path = tmp_path / "data.jsonl"
    candidates_path = tmp_path / "candidates.jsonl"
    example = V2Example.from_jir(
        example_id="x",
        input="太郎が出発するか？",
        target_jir="事実 F1: 出発する(主体=太郎)\n質問 Q1: 出発する(主体=太郎) = ?",
    )
    dump_jsonl([example], data_path)
    candidates_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "x",
                        "candidate_id": "a",
                        "predicted_jir": "質問 Q1: 出発する(主体=太郎) = ?",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "x",
                        "candidate_id": "b",
                        "predicted_jir": example.target_jir,
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    candidate_sets = load_candidate_sets(candidates_path, load_jsonl(data_path))

    assert len(candidate_sets) == 1
    assert candidate_sets[0].expected_jir == example.target_jir
    assert len(candidate_sets[0].candidates) == 2


def test_ranker_cli_writes_ranked_jsonl(tmp_path, capsys):
    candidates_path = tmp_path / "candidates.jsonl"
    output_path = tmp_path / "ranked.jsonl"
    candidates_path.write_text(
        json.dumps(
            {
                "id": "case-1",
                "input": "太郎が出発する。",
                "expected_jir": "事実 F1: 出発する(主体=太郎) = 真",
                "candidates": [
                    {
                        "id": "bad",
                        "jir": "事実 F1: 出発する(主体=?X) = 真",
                        "model_score": 10,
                    },
                    {
                        "id": "good",
                        "jir": "事実 F1: 出発する(主体=太郎) = 真",
                        "model_score": 0,
                    },
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    code = ranker_main(
        [
            "--candidates",
            str(candidates_path),
            "--output",
            str(output_path),
            "--format",
            "json",
            "--fail-under-top1-content",
            "1.0",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    ranked_row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])

    assert code == 0
    assert printed["summary"]["top1_content_match"] == 1
    assert ranked_row["best_candidate_id"] == "good"
