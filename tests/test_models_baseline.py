import json

from kotowake.models.baseline import (
    MemoryRuleBridgeBaseline,
    main,
    run_baseline,
    split_examples,
)
from kotowake.v2.dataset import V2Example, dump_jsonl


def _example(example_id: str, natural: str, jir: str, split: str = "") -> V2Example:
    metadata = {"split": split} if split else {}
    return V2Example.from_jir(
        example_id=example_id,
        input=natural,
        target_jir=jir,
        metadata=metadata,
    )


def test_memory_baseline_predicts_seen_input():
    example = _example(
        "x",
        "太郎が出発する。",
        "事実 F1: 出発する(主体=太郎) = 真",
    )
    model = MemoryRuleBridgeBaseline()
    model.fit([example])

    prediction = model.predict(example)

    assert prediction.source == "memory"
    assert prediction.predicted_jir == example.target_jir


def test_split_examples_honors_metadata_split():
    train_example = _example(
        "train",
        "太郎が出発する。",
        "事実 F1: 出発する(主体=太郎) = 真",
        "train",
    )
    eval_example = _example(
        "eval",
        "花子が到着する。",
        "事実 F1: 到着する(主体=花子) = 真",
        "test",
    )

    train, eval_items = split_examples([train_example, eval_example])

    assert train == [train_example]
    assert eval_items == [eval_example]


def test_run_baseline_reports_eval_scores_for_memory_prediction():
    train = _example(
        "train",
        "太郎が出発する。",
        "事実 F1: 出発する(主体=太郎) = 真",
        "train",
    )
    eval_item = _example(
        "eval",
        "太郎が出発する。",
        "事実 F1: 出発する(主体=太郎) = 真",
        "test",
    )

    report = run_baseline([train, eval_item])

    assert report.train_total == 1
    assert report.eval_total == 1
    assert report.summary.content_match == 1
    assert report.predictions[0].source == "memory"


def test_baseline_cli_writes_report_and_predictions(tmp_path, capsys):
    data = tmp_path / "data.jsonl"
    report_path = tmp_path / "report.txt"
    prediction_path = tmp_path / "predictions.jsonl"
    train = _example(
        "train",
        "太郎が出発する。",
        "事実 F1: 出発する(主体=太郎) = 真",
        "train",
    )
    eval_item = _example(
        "eval",
        "太郎が出発する。",
        "事実 F1: 出発する(主体=太郎) = 真",
        "test",
    )
    dump_jsonl([train, eval_item], data)

    code = main(
        [
            "--data",
            str(data),
            "--output-report",
            str(report_path),
            "--output-predictions",
            str(prediction_path),
            "--format",
            "json",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    prediction = json.loads(prediction_path.read_text(encoding="utf-8").splitlines()[0])

    assert code == 0
    assert printed["summary"]["content_match"] == 1
    assert "Tiny Natural-to-JIR Baseline" in report_path.read_text(encoding="utf-8")
    assert prediction["source"] == "memory"
