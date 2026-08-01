import json

import pytest

pytest.importorskip("fugashi")

from kotowake.v2.e2e import main, run_natural_e2e
from kotowake.v2.ranker import Candidate


def test_natural_e2e_accepts_complete_fact_input():
    result = run_natural_e2e("太郎が資料を確認した。")

    assert result.accepted
    assert result.selected_candidate_id == "rule-bridge"
    assert "確認する(主体=太郎, 対象=資料)" in result.selected_jir
    assert "登録: 事実1件" in result.answer
    assert result.pipeline is not None
    assert result.pipeline.ast.facts
    assert result.inference_policy == "rule_only"
    assert result.override_gate is not None
    assert result.override_gate.reason.value == "rule_only_policy"
    assert not result.override_applied


def test_natural_e2e_default_keeps_rule_even_with_a_high_scoring_alternative():
    alternative = Candidate(
        "nn",
        "事実 F1: 誤る(主体=太郎, 対象=資料) = 真",
        model_score=1_000_000.0,
    )

    result = run_natural_e2e(
        "太郎が資料を確認した。",
        additional_candidates=(alternative,),
    )

    assert result.accepted
    assert result.selected_candidate_id == "rule-bridge"
    assert [item.candidate_id for item in result.ranking.ranked] == ["rule-bridge"]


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
    assert payload["inference_policy"] == "rule_only"
    assert payload["override_gate"]["reason"] == "rule_only_policy"
    assert payload["override_applied"] is False
