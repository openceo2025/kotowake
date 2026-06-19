import json

from kotowake.v2.dataset import V2Example, dump_jsonl
from kotowake.v2.ranker import Candidate, CandidateSet
from kotowake.v2.ranker_eval import build_ranker_eval_report, main


def _example() -> V2Example:
    return V2Example.from_jir(
        example_id="case-1",
        input="太郎が出発するか？",
        target_jir="事実 F1: 出発する(主体=太郎)\n質問 Q1: 出発する(主体=太郎) = ?",
        metadata={"review_action": "accept"},
    )


def test_ranker_eval_report_summarizes_reviewed_candidates():
    example = _example()
    candidate_set = CandidateSet(
        example.example_id,
        example.input,
        (
            Candidate("nn-bad", "質問 Q1: 出発する(主体=太郎) = ?", 100.0),
            Candidate("nn-good", example.target_jir, -10.0),
        ),
        example.target_jir,
    )

    report, rankings = build_ranker_eval_report((example,), (candidate_set,))

    assert report.summary.total == 1
    assert report.summary.top1_content_match == 1
    assert report.items[0].best_candidate_id == "nn-good"
    assert rankings[0].best is not None


def test_ranker_eval_cli_writes_report_and_rankings(tmp_path, capsys):
    data_path = tmp_path / "accepted.jsonl"
    candidates_path = tmp_path / "candidates.jsonl"
    report_path = tmp_path / "report.json"
    ranked_path = tmp_path / "ranked.jsonl"
    example = _example()
    dump_jsonl([example], data_path)
    candidates_path.write_text(
        json.dumps(
            {
                "id": example.example_id,
                "candidates": [
                    {
                        "id": "nn-good",
                        "jir": example.target_jir,
                        "model_score": 0,
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    code = main(
        [
            "--data",
            str(data_path),
            "--candidates",
            str(candidates_path),
            "--output-report",
            str(report_path),
            "--output-ranked",
            str(ranked_path),
            "--format",
            "json",
            "--fail-under-top1-content",
            "1.0",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    ranked = json.loads(ranked_path.read_text(encoding="utf-8").splitlines()[0])

    assert code == 0
    assert printed["summary"]["top1_content_match"] == 1
    assert report["top1_candidate_counts"] == {"nn-good": 1}
    assert ranked["best_candidate_id"] == "nn-good"
