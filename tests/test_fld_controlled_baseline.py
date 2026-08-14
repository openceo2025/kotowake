from kotowake.v2.fld.baseline import (
    BaselineContractError,
    build_rule_only_predictions,
    stable_id_digest,
)
from kotowake.v2.fld.controlled import ControlledCorpusSpec, generate_controlled_examples


def test_stable_id_digest_is_order_independent():
    assert stable_id_digest(("b", "a")) == stable_id_digest(("a", "b"))
    assert stable_id_digest(("a", "b")) != stable_id_digest(("a", "c"))


def test_rule_only_predictions_call_converter_with_input_only():
    examples = generate_controlled_examples(ControlledCorpusSpec(families=1, surface_variants=2))
    seen: list[str] = []

    def converter(text: str):
        seen.append(text)
        return "質問 Q1: 確認(対象=設備) = ?"

    run = build_rule_only_predictions(examples[:2], converter=converter)
    assert seen == [example.input for example in examples[:2]]
    assert set(run.predictions) == {example.example_id for example in examples[:2]}
    assert all(prediction["jir"] for prediction in run.predictions.values())


def test_rule_only_prediction_failure_is_recorded_and_does_not_use_gold():
    examples = generate_controlled_examples(ControlledCorpusSpec(families=1, surface_variants=2))

    def converter(_text: str):
        raise RuntimeError("synthetic converter failure")

    run = build_rule_only_predictions(examples[:1], converter=converter)
    assert len(run.conversion_failures) == 1
    assert run.predictions[examples[0].example_id]["jir"] == ""


def test_baseline_contract_error_is_distinct():
    assert issubclass(BaselineContractError, ValueError)
