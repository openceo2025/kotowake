import json

import pytest

pytest.importorskip("fugashi")

from kotowake.v2.e2e import main, run_natural_e2e


def test_natural_e2e_accepts_complete_fact_input():
    result = run_natural_e2e("太郎が資料を確認した。")

    assert result.accepted
    assert result.selected_candidate_id == "rule-bridge"
    assert "確認する(主体=太郎, 対象=資料)" in result.selected_jir
    assert "登録: 事実1件" in result.answer
    assert result.pipeline is not None
    assert result.pipeline.ast.facts


def test_natural_e2e_rejects_holes_with_clarification_question():
    result = run_natural_e2e("資料を確認した。")

    assert not result.accepted
    assert result.holes[0]["role"] == "主体"
    assert "省略された項" in result.answer
    assert "確認する の 主体 は何か？" in result.answer
    assert result.pipeline is not None


def test_e2e_cli_outputs_json(tmp_path, capsys):
    code = main(["--input", "太郎が資料を確認した。", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["accepted"]
    assert payload["selected_candidate_id"] == "rule-bridge"
    assert payload["pipeline"]["ast"]["facts"]
