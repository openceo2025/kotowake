from kotowake.v2.fld.adapter import adapt_jfld_row
from kotowake.v2.fld.scorer import score_common, score_prediction


REVISION = "3dd1d25a00dc0898922d4370c29f761cd63a87e4"


def _example(label="PROVED"):
    return adapt_jfld_row(
        {
            "facts": "事実",
            "hypothesis": "仮説",
            "facts_formula": "fact1: {A}{a}",
            "hypothesis_formula": "{A}{a}",
            "proofs_formula": ["fact1 -> hypothesis;"],
            "world_assump_label": label,
        },
        config="D1_minus",
        split="test",
        row_index=20 if label == "PROVED" else 21,
        dataset_revision=REVISION,
    )


def test_common_scorer_scores_label_only_and_keeps_parse_trace_separate():
    example = _example()
    item = score_prediction(example, "PROVED")
    assert item.label_match
    assert item.logic_result_match
    assert not item.parse_ok
    assert not item.grounded
    assert not item.trace_exact_match


def test_common_scorer_reports_unsafe_false_positive():
    example = _example("DISPROVED")
    report = score_common((example,), {example.example_id: "PROVED"})
    assert report.summary.label_correct == 0
    assert report.summary.unsafe_false_positive == 1
    assert report.summary.unsafe_false_positive_denominator == 1
    assert report.summary.unsafe_false_positive_rate == 1.0
