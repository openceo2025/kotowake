import json

from kotowake.v2.dataset import V2Example, dump_jsonl
from kotowake.v2.verbalizer_baseline import (
    build_baseline_answer_candidate_sets,
    main,
    render_trace_baseline_answer,
    run_verbalizer_baseline,
)


def _query_example() -> V2Example:
    return V2Example.from_jir(
        example_id="case-1",
        input="太郎が出発する。太郎は出発するか？",
        target_jir="事実 F1: 出発する(主体=太郎)\n質問 Q1: 出発する(主体=太郎) = ?",
    )


def test_trace_baseline_answer_contains_query_and_trace():
    example = _query_example()

    answer = render_trace_baseline_answer(example)

    assert "Q1 への回答" in answer
    assert "出発する(主体=太郎) = 真" in answer
    assert example.trace[0].message in answer


def test_verbalizer_baseline_is_trace_grounded():
    example = _query_example()

    report = run_verbalizer_baseline([example])

    assert report.summary.total == 1
    assert report.summary.top1_grounded == 1
    assert report.rankings[0].best is not None
    assert report.rankings[0].best.candidate_id == "trace-baseline"


def test_baseline_candidate_builder_can_skip_non_query_examples():
    query = _query_example()
    fact_only = V2Example.from_jir(
        example_id="fact-only",
        input="花子が到着する。",
        target_jir="事実 F1: 到着する(主体=花子)",
    )

    candidate_sets = build_baseline_answer_candidate_sets(
        [query, fact_only],
        queries_only=True,
    )

    assert [item.example_id for item in candidate_sets] == ["case-1"]


def test_verbalizer_baseline_cli_writes_outputs(tmp_path, capsys):
    data = tmp_path / "data.jsonl"
    candidates = tmp_path / "answers.jsonl"
    ranked = tmp_path / "ranked.jsonl"
    report = tmp_path / "report.json"
    example = _query_example()
    dump_jsonl([example], data)

    code = main(
        [
            "--data",
            str(data),
            "--output-candidates",
            str(candidates),
            "--output-ranked",
            str(ranked),
            "--output-report",
            str(report),
            "--format",
            "json",
            "--fail-under-grounded",
            "1.0",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    report_obj = json.loads(report.read_text(encoding="utf-8"))
    candidate = json.loads(candidates.read_text(encoding="utf-8").splitlines()[0])

    assert code == 0
    assert printed["summary"]["top1_grounded"] == 1
    assert report_obj["top1_candidate_counts"] == {"trace-baseline": 1}
    assert candidate["candidates"][0]["id"] == "trace-baseline"
    assert ranked.exists()
