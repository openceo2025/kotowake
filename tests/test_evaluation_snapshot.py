import json

from kotowake.evaluation.snapshot import (
    build_snapshot,
    compare_snapshot_dicts,
    main,
)


def test_build_snapshot_includes_golden_and_pipeline_metrics():
    snapshot = build_snapshot(["examples/v2_golden_l6.jsonl"])
    payload = snapshot.to_dict()

    assert payload["golden"]["overall"]["total"] == 5
    assert payload["golden"]["by_capability"]["L6"]["content_match"] == 5
    assert payload["pipeline"]["total"] == 5
    assert payload["pipeline"]["valid_ok"] == 5
    assert payload["pipeline"]["grounded"] == 5


def test_compare_snapshot_dicts_reports_regression():
    current = build_snapshot(["examples/v2_golden_l6.jsonl"]).to_dict()
    baseline = json.loads(json.dumps(current))
    baseline["golden"]["overall"]["content_match"] = 6

    issues = compare_snapshot_dicts(baseline, current)

    assert any("golden.overall.content_match" in issue for issue in issues)


def test_snapshot_cli_writes_json(tmp_path):
    output = tmp_path / "snapshot.json"

    exit_code = main(["--data", "examples/v2_golden_l6.jsonl", "--output", str(output)])
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["schema_version"] == 1
    assert payload["pipeline"]["query_count"] >= 5
