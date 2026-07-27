import json

import pytest

pytest.importorskip("fugashi")

from kotowake.v2.candidate_merge import (
    build_rule_bridge_candidate,
    main,
    merge_candidate_sets,
)
from kotowake.v2.dataset import V2Example, dump_jsonl
from kotowake.v2.ranker import Candidate, CandidateSet, load_candidate_sets


def test_rule_bridge_candidate_contains_holes_for_omissions():
    example = V2Example.from_jir(
        example_id="x",
        input="資料を確認した。",
        target_jir="事実 F1: 確認する(対象=資料)",
    )

    candidate = build_rule_bridge_candidate(example)

    assert candidate.candidate_id == "rule-bridge"
    assert "確認する(対象=資料)" in candidate.jir
    assert candidate.metadata["source"] == "rule_bridge"
    assert candidate.metadata["holes"][0]["role"] == "主体"


def test_merge_candidate_sets_combines_rule_and_model_candidates():
    example = V2Example.from_jir(
        example_id="x",
        input="太郎が資料を確認した。",
        target_jir="事実 F1: 確認する(主体=太郎, 対象=資料)",
    )
    model_set = CandidateSet(
        "x",
        example.input,
        (Candidate("nn-1", "事実 F1: 確認する(対象=資料)", model_score=-1.0),),
        example.target_jir,
    )

    merged = merge_candidate_sets([example], [model_set])

    assert len(merged) == 1
    assert [candidate.candidate_id for candidate in merged[0].candidates] == [
        "rule-bridge",
        "nn-1",
    ]


def test_rule_bridge_handles_simple_query():
    """Phase B で単純な質問文が受理されることを確認。"""
    example = V2Example.from_jir(
        example_id="x",
        input="処理可能か？",
        target_jir="質問 Q1: 処理可能(対象=資料) = ?",
    )

    candidate = build_rule_bridge_candidate(example)

    assert candidate.candidate_id == "rule-bridge"
    # Phase B のコンバータは質問を受理する
    assert "質問" in candidate.jir
    assert "処理" in candidate.jir


def test_candidate_merge_cli_writes_ranker_compatible_jsonl(tmp_path, capsys):
    example = V2Example.from_jir(
        example_id="x",
        input="太郎が資料を確認した。",
        target_jir="事実 F1: 確認する(主体=太郎, 対象=資料)",
    )
    data = tmp_path / "data.jsonl"
    output = tmp_path / "merged.jsonl"
    dump_jsonl([example], data)

    exit_code = main(["--data", str(data), "--output", str(output), "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    loaded = load_candidate_sets(output)

    assert exit_code == 0
    assert payload["total"] == 1
    assert loaded[0].candidates[0].candidate_id == "rule-bridge"
