import json

from kotowake.evaluation.failures import (
    BUCKET_CLEAN,
    BUCKET_PARSE,
    BUCKET_VALIDATE,
    build_failure_report,
    load_failure_inputs,
    main,
)


def test_failure_report_buckets_clean_parse_and_validate(tmp_path):
    path = tmp_path / "candidates.jsonl"
    rows = [
        {
            "id": "ok",
            "input": "太郎が出発するか？",
            "target_jir": "事実 F1: 出発する(主体=太郎)\n質問 Q1: 出発する(主体=太郎) = ?",
        },
        {"id": "parse", "target_jir": "これはJIRではない"},
        {
            "id": "validate",
            "target_jir": "規則 R1: もし 出発する(主体=太郎)=真 ならば 到着する(主体=?X)=真",
        },
    ]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    report = build_failure_report(load_failure_inputs(path))

    assert report.counts[BUCKET_CLEAN] == 1
    assert report.counts[BUCKET_PARSE] == 1
    assert report.counts[BUCKET_VALIDATE] == 1
    assert not report.ok


def test_failure_report_cli_json_and_fail_on_errors(tmp_path, capsys):
    path = tmp_path / "candidates.jsonl"
    path.write_text(
        json.dumps({"id": "parse", "target_jir": "bad"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    exit_code = main(["--input", str(path), "--format", "json", "--fail-on-errors"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 1
    assert payload["counts"]["parse"] == 1
