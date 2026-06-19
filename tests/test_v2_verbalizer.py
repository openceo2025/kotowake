import json

from kotowake.v2.authoring import build_examples, preset_cases
from kotowake.v2.dataset import dump_jsonl
from kotowake.v2.verbalizer import (
    build_verbalizer_pairs,
    load_answer_candidate_sets,
    main as verbalizer_main,
    rank_answer_candidates,
    trace_source,
)


def _query_example():
    examples = build_examples(preset_cases("seed")).examples
    return next(example for example in examples if example.logic_result.queries)


def test_trace_source_contains_only_logic_result_and_trace_payload():
    example = _query_example()
    source = json.loads(trace_source(example))

    assert source["input"] == example.input
    assert source["logic_result"]["queries"]
    assert source["trace"]
    assert "target_jir" not in source
    assert "answer" not in source


def test_build_verbalizer_pairs_exports_trace_to_answer_rows():
    example = _query_example()
    pairs = build_verbalizer_pairs([example], source_format="text")

    assert len(pairs) == 1
    assert "Trace:" in pairs[0].source
    assert pairs[0].answer == example.answer
    assert pairs[0].metadata["task"] == "trace_to_answer"


def test_rank_answer_candidates_prefers_grounded_answer_over_model_score(tmp_path):
    example = _query_example()
    candidates = tmp_path / "answers.jsonl"
    candidates.write_text(
        json.dumps(
            {
                "id": example.example_id,
                "candidates": [
                    {
                        "id": "ungrounded-high-score",
                        "answer": "結論だけを述べる。",
                        "model_score": 100,
                    },
                    {
                        "id": "grounded-low-score",
                        "answer": example.answer,
                        "model_score": -10,
                    },
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    candidate_sets = load_answer_candidate_sets(candidates)
    summary, rankings = rank_answer_candidates([example], candidate_sets)

    assert summary.top1_grounded == 1
    assert rankings[0].best is not None
    assert rankings[0].best.candidate_id == "grounded-low-score"
    assert rankings[0].best.exact_match


def test_verbalizer_cli_exports_pairs_and_evaluates_candidates(tmp_path, capsys):
    example = _query_example()
    data = tmp_path / "data.jsonl"
    pairs = tmp_path / "pairs.jsonl"
    candidates = tmp_path / "answers.jsonl"
    report = tmp_path / "report.jsonl"
    dump_jsonl([example], data)
    candidates.write_text(
        json.dumps(
            {
                "id": example.example_id,
                "candidate_id": "a",
                "answer": example.answer,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    code = verbalizer_main(
        [
            "--data",
            str(data),
            "--output",
            str(pairs),
            "--candidates",
            str(candidates),
            "--report-output",
            str(report),
            "--format",
            "json",
            "--fail-under-grounded",
            "1.0",
        ]
    )
    printed = json.loads(capsys.readouterr().out)

    assert code == 0
    assert pairs.exists()
    assert report.exists()
    assert printed["summary"]["top1_grounded"] == 1
    assert json.loads(report.read_text(encoding="utf-8").splitlines()[0])[
        "best_candidate_id"
    ] == "a"
