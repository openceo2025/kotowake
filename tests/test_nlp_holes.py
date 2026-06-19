import pytest

pytest.importorskip("fugashi")

from kotowake.nlp.converter import natural_to_jir_result
from kotowake.nlp.holes import HoleProposal, propose_holes_from_jir


def test_omitted_subject_becomes_hole_proposal():
    result = natural_to_jir_result("資料を確認した。")

    assert "確認する(対象=資料)" in result.jir
    assert result.holes[0].role == "主体"
    assert result.holes[0].statement_id == "F1"


def test_omitted_object_becomes_hole_proposal():
    result = natural_to_jir_result("太郎が確認した。")
    roles = {hole.role for hole in result.holes}

    assert "対象" in roles


def test_complete_arguments_have_no_holes():
    result = natural_to_jir_result("太郎が資料を確認した。")

    assert result.holes == ()


def test_hole_proposal_json_roundtrip():
    hole = propose_holes_from_jir("事実 F1: 確認する(対象=資料)")[0]
    restored = HoleProposal.from_jsonable(hole.to_jsonable())

    assert restored == hole
