import json

from kotowake.evaluation.report import build_capability_report, main
from kotowake.v2.dataset import load_jsonl


def test_capability_report_groups_examples_by_metadata():
    examples = load_jsonl("examples/v2_golden_l6.jsonl")

    report = build_capability_report(examples)

    assert report.overall.total == len(examples)
    assert set(report.by_capability) == {"L6"}
    assert report.by_capability["L6"].content_match == len(examples)
    assert all(item.capability == "L6" for item in report.items)


def test_capability_report_cli_outputs_json(capsys):
    exit_code = main(["--data", "examples/v2_golden_l6.jsonl", "--format", "json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 0
    assert payload["overall"]["total"] == 5
    assert payload["by_capability"]["L6"]["content_match"] == 5


def test_capability_report_marks_unlabeled_examples():
    examples = load_jsonl("examples/v2_golden.jsonl")

    report = build_capability_report(examples, capability_key="missing")

    assert set(report.by_capability) == {"UNLABELED"}
