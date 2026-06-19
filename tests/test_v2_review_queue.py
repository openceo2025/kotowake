import json

from kotowake.v2.authoring import load_cases_jsonl
from kotowake.v2.dataset import load_jsonl
from kotowake.v2.review_queue import (
    ACTION_ACCEPT,
    ACTION_REJECT,
    ACTION_REWRITE,
    apply_review_queue,
    load_decisions_jsonl,
    main,
)


def _write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_review_queue_accepts_rejects_and_rewrites(tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    _write_jsonl(
        candidates,
        [
            {
                "id": "accept",
                "input": "太郎が出発するか？",
                "target_jir": "事実 F1: 出発する(主体=太郎)\n質問 Q1: 出発する(主体=太郎) = ?",
                "metadata": {"capability": "L0"},
            },
            {"id": "reject", "input": "bad", "target_jir": "bad"},
            {"id": "rewrite", "input": "bad", "target_jir": "bad"},
        ],
    )
    _write_jsonl(
        decisions,
        [
            {"id": "accept", "action": ACTION_ACCEPT, "reason": "clean"},
            {"id": "reject", "action": ACTION_REJECT, "reason": "wrong target"},
            {
                "id": "rewrite",
                "action": ACTION_REWRITE,
                "reason": "fixed JIR",
                "input": "花子が到着するか？",
                "target_jir": "事実 F1: 到着する(主体=花子)\n質問 Q1: 到着する(主体=花子) = ?",
            },
        ],
    )

    result = apply_review_queue(
        load_cases_jsonl(candidates),
        load_decisions_jsonl(decisions),
    )

    assert result.ok
    assert len(result.accepted_examples) == 2
    assert result.rejected == 1


def test_review_queue_cli_writes_outputs(tmp_path, capsys):
    candidates = tmp_path / "candidates.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    accepted = tmp_path / "accepted.jsonl"
    report = tmp_path / "report.json"
    _write_jsonl(
        candidates,
        [
            {
                "id": "accept",
                "input": "太郎が出発するか？",
                "target_jir": "事実 F1: 出発する(主体=太郎)\n質問 Q1: 出発する(主体=太郎) = ?",
                "metadata": {"capability": "L0"},
            }
        ],
    )
    _write_jsonl(decisions, [{"id": "accept", "action": ACTION_ACCEPT}])

    exit_code = main(
        [
            "--candidates",
            str(candidates),
            "--decisions",
            str(decisions),
            "--accepted-output",
            str(accepted),
            "--report-output",
            str(report),
            "--format",
            "json",
            "--fail-on-pending",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["accepted"] == 1
    assert load_jsonl(accepted)[0].example_id == "accept"
    assert json.loads(report.read_text(encoding="utf-8"))["ok"]
