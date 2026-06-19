import json
import subprocess
import sys

from kotowake.evaluation.v2 import evaluate_examples, load_predictions, main as eval_main
from kotowake.v2.dataset import load_jsonl
from kotowake.v2.grounding import check_trace_grounding
from kotowake.v2.pipeline import main as pipeline_main, run_jir_pipeline


CASE5_JIR = """
規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真
例外 R2: もし 遅延(対象=部品納入)=真 ならば 納期短縮(可能)=偽
事実 F1: 仕様変更() = 偽
事実 F2: 遅延(対象=部品納入) = 真
質問 Q1: 納期短縮(可能) = ?
"""


def test_v2_pipeline_runs_jir_to_ast_logic_trace_answer():
    result = run_jir_pipeline(CASE5_JIR)

    assert result.parse_ok
    assert result.valid_ok
    assert result.grounded
    assert result.logic_result.queries[0]["value"] == "偽"
    assert result.ast.rules[0].kind == "規則"
    assert any(record.kind == "rule_firing" for record in result.trace)
    assert "納期短縮(可能) = 偽" in result.answer
    assert "例外規則の優先" in result.answer


def test_v2_pipeline_runs_quantified_closed_world_case():
    result = run_jir_pipeline(
        """
事実 D1: 人(主体=太郎)
事実 D2: 人(主体=花子)
事実 F1: 提出する(主体=太郎)
閉世界 C1: 提出する(主体=?X) in 人
量化 Q1: 全称 ?X in 人: 提出する(主体=?X) = 真
質問 Q2: 提出する(主体=花子) = ?
"""
    )

    assert result.parse_ok
    assert result.valid_ok
    assert result.grounded
    assert result.logic_result.queries[0]["value"] == "偽"
    assert result.logic_result.queries[1]["value"] == "偽"
    assert any(record.source_kind == "閉世界" for record in result.trace)
    assert "全称" in result.answer
    assert "提出する(主体=花子) = 偽" in result.answer


def test_v2_pipeline_runs_constraint_rule_case():
    result = run_jir_pipeline(
        """
事実 F1: 価格(対象=商品A, 値=80)
事実 F2: 予算(対象=商品A, 値=100)
規則 R1: もし 価格(対象=?X, 値=?P)=真 かつ 予算(対象=?X, 値=?B)=真 かつ 以下(左=?P, 右=?B)=真 ならば 購入可能(対象=?X)=真
質問 Q1: 購入可能(対象=商品A) = ?
"""
    )

    assert result.parse_ok
    assert result.valid_ok
    assert result.grounded
    assert result.logic_result.queries[0]["value"] == "真"
    assert any(record.kind == "solver_evaluation" for record in result.trace)
    assert "制約評価" in result.answer
    assert "購入可能(対象=商品A) = 真" in result.answer


def test_trace_grounding_rejects_missing_trace_message():
    result = run_jir_pipeline(CASE5_JIR)
    shortened_answer = "結論:\n  納期短縮(可能) = 偽"

    report = check_trace_grounding(
        shortened_answer,
        result.logic_result,
        result.trace,
    )

    assert not report.grounded
    assert any("missing trace message" in error for error in report.errors)


def test_pipeline_cli_json_output(capsys):
    code = pipeline_main(["--jir", "事実 F1: 帰宅する(主体=部長)", "--format", "json"])
    out = capsys.readouterr().out
    obj = json.loads(out)

    assert code == 0
    assert obj["parse_ok"] is True
    assert obj["valid_ok"] is True
    assert obj["answer"] == "登録: 事実1件"


def test_pipeline_module_cli_subprocess():
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kotowake.v2.pipeline",
            "--jir",
            "事実 F1: 帰宅する(主体=部長)",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "登録: 事実1件" in proc.stdout


def test_evaluation_cli_self_check(capsys):
    code = eval_main([
        "--data",
        "examples/v2_golden.jsonl",
        "--fail-under-content",
        "1.0",
    ])
    out = capsys.readouterr().out

    assert code == 0
    assert "content_match: 5/5 (100.0%)" in out


def test_evaluation_cli_predictions_file(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "v2-case-001",
                        "predicted_jir": "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "v2-case-002",
                        "predicted_jir": "事実 F1: 渡す() = 真",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    examples = load_jsonl("examples/v2_golden.jsonl")[:2]
    summary, _items = evaluate_examples(examples, load_predictions(predictions))

    assert summary.total == 2
    assert summary.content_match == 1
    assert summary.role_f1 < 1.0
