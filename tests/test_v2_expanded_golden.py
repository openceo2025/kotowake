from collections import Counter

from kotowake.evaluation.v2 import evaluate_examples
from kotowake.v2.authoring import build_examples, load_cases_jsonl
from kotowake.v2.dataset import load_jsonl, validate_example
from kotowake.v2.export_pairs import natural_to_jir_pairs
from kotowake.v2.phase3_cases import phase3_curated_cases


def test_expanded_candidates_all_pass_authoring_gate():
    cases = load_cases_jsonl("examples/v2_candidates_l0_l3.jsonl")
    result = build_examples(cases)

    assert len(cases) >= 50
    assert result.ok
    assert len(result.examples) == len(cases)


def test_expanded_golden_loads_and_covers_l0_l3():
    examples = load_jsonl("examples/v2_golden_expanded.jsonl")
    capabilities = Counter(example.metadata.get("capability") for example in examples)

    assert len(examples) >= 50
    assert all(not validate_example(example) for example in examples)
    assert capabilities["L0"] >= 15
    assert capabilities["L1"] >= 10
    assert capabilities["L2"] >= 8
    assert capabilities["L3"] >= 8
    assert any(example.logic_result.queries for example in examples)
    assert any(example.trace for example in examples)


def test_expanded_golden_self_evaluates_exactly_and_exports_pairs():
    examples = load_jsonl("examples/v2_golden_expanded.jsonl")
    summary, _items = evaluate_examples(examples)
    pairs = natural_to_jir_pairs(examples)

    assert summary.total == len(examples)
    assert summary.content_match == len(examples)
    assert summary.role_f1 == 1.0
    assert len(pairs) == len(examples)
    assert all(row["natural"] and row["jir"] for row in pairs)


def test_l4_l5_candidates_all_pass_authoring_gate():
    cases = load_cases_jsonl("examples/v2_candidates_l4_l5.jsonl")
    result = build_examples(cases)

    assert len(cases) >= 6
    assert result.ok
    assert len(result.examples) == len(cases)


def test_l4_l5_golden_loads_and_self_evaluates():
    examples = load_jsonl("examples/v2_golden_l4_l5.jsonl")
    capabilities = Counter(example.metadata.get("capability") for example in examples)
    summary, _items = evaluate_examples(examples)

    assert len(examples) >= 6
    assert all(not validate_example(example) for example in examples)
    assert capabilities["L4"] >= 4
    assert capabilities["L5"] >= 2
    assert summary.content_match == len(examples)
    assert summary.role_f1 == 1.0
    assert any(
        record.source_kind == "閉世界"
        for example in examples
        for record in example.trace
    )
    assert any(
        record.source_kind == "限定"
        for example in examples
        for record in example.trace
    )


def test_l6_candidates_all_pass_authoring_gate():
    cases = load_cases_jsonl("examples/v2_candidates_l6.jsonl")
    result = build_examples(cases)

    assert len(cases) >= 5
    assert result.ok
    assert len(result.examples) == len(cases)


def test_l6_golden_loads_and_self_evaluates():
    examples = load_jsonl("examples/v2_golden_l6.jsonl")
    capabilities = Counter(example.metadata.get("capability") for example in examples)
    summary, _items = evaluate_examples(examples)

    assert len(examples) >= 5
    assert all(not validate_example(example) for example in examples)
    assert capabilities["L6"] >= 5
    assert summary.content_match == len(examples)
    assert summary.role_f1 == 1.0
    assert any(
        record.kind == "solver_evaluation"
        for example in examples
        for record in example.trace
    )


def test_phase3_curated_cases_generate_200_authoring_examples():
    cases = phase3_curated_cases()
    result = build_examples(cases)

    assert len(cases) == 200
    assert result.ok
    assert len(result.examples) == 200


def test_phase3_200_golden_loads_and_self_evaluates():
    cases = load_cases_jsonl("examples/v2_candidates_phase3_200.jsonl")
    examples = load_jsonl("examples/v2_golden_phase3_200.jsonl")
    capabilities = Counter(example.metadata.get("capability") for example in examples)
    summary, _items = evaluate_examples(examples)

    assert len(cases) == 200
    assert len(examples) == 200
    assert all(not validate_example(example) for example in examples)
    assert set(capabilities) == {"L0", "L1", "L2", "L3", "L4", "L5", "L6"}
    assert capabilities["L0"] >= 40
    assert capabilities["L6"] >= 25
    assert summary.content_match == len(examples)
    assert summary.role_f1 == 1.0
