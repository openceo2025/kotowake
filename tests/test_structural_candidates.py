from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.jir.parser import parse_document
from kotowake.v2.structural_candidates import generate_structural_candidates


def test_exception_marker_adds_exception_and_priority_candidate():
    sentence = "通常条件が成立する。ただし、緊急条件が成立した場合は、処理は不可である。"
    rule = (
        "事実 F1: 通常条件() = 真\n"
        "規則 R1: もし 通常条件() = 真 ならば 処理(対象=案件, 可能) = 真\n"
        "規則 R2: もし 緊急条件() = 真 ならば 処理(対象=案件, 可能) = 偽\n"
        "質問 Q1: 処理(対象=案件, 可能) = ?"
    )
    result = generate_structural_candidates("x", sentence, rule)
    assert result.candidates[0].operation == "rule"
    candidate = next(item for item in result.candidates if item.operation == "exception_priority")
    parse_document(candidate.jir)
    assert "例外 R2:" in candidate.jir
    assert "優先: R2 > R1" in candidate.jir


def test_quantifier_marker_adds_typed_query_candidate():
    sentence = "全員の担当者が書類を提出確認したかを確認する。"
    rule = (
        "事実 F1: 提出確認(主体=太郎, 対象=書類) = 真\n"
        "質問 Q1: 提出確認(主体=太郎, 対象=書類) = ?"
    )
    result = generate_structural_candidates("x", sentence, rule)
    candidate = next(item for item in result.candidates if item.operation == "quantification")
    parse_document(candidate.jir)
    assert "量化 Q1: 全称 ?X in 担当者:" in candidate.jir


def test_structural_candidates_fail_closed_without_input_marker():
    sentence = "通常条件が成立する。処理は可能である。"
    rule = "規則 R1: もし 通常条件() = 真 ならば 処理(可能) = 真"
    result = generate_structural_candidates("x", sentence, rule)
    assert result.jirs == (rule,)


def test_structural_candidate_reaches_expected_ast_content():
    sentence = "ただし、緊急条件が成立した場合は、処理は不可である。"
    base = (
        "規則 R1: もし 通常条件() = 真 ならば 処理(対象=案件, 可能) = 真\n"
        "規則 R2: もし 緊急条件() = 真 ならば 処理(対象=案件, 可能) = 偽\n"
        "質問 Q1: 処理(対象=案件, 可能) = ?"
    )
    target = (
        "規則 R1: もし 通常条件() = 真 ならば 処理(対象=案件, 可能) = 真\n"
        "例外 R2: もし 緊急条件() = 真 ならば 処理(対象=案件, 可能) = 偽\n"
        "優先: R2 > R1\n"
        "質問 Q1: 処理(対象=案件, 可能) = ?"
    )
    result = generate_structural_candidates("x", sentence, base)
    candidate = next(item.jir for item in result.candidates if item.operation == "exception_priority")
    assert evaluate_jir_prediction(target, candidate).content_match
