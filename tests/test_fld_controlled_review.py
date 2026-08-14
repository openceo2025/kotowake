from dataclasses import replace

from kotowake.v2.fld.controlled import ControlledCorpusSpec, generate_controlled_examples
from kotowake.v2.fld.controlled_review import (
    SurfaceReviewPolicy,
    review_controlled_surface,
)


def test_surface_review_rejects_missing_added_variants():
    examples = generate_controlled_examples(ControlledCorpusSpec(families=2, surface_variants=2))
    review = review_controlled_surface(examples)
    assert review["ok"] is False
    assert review["variant_counts"] == {0: 24, 1: 24}
    assert {tuple(item["missing_variants"]) for item in review["missing_variants"]} == {(2, 3)}


def test_surface_review_accepts_four_variants_and_detects_binding_tamper():
    examples = generate_controlled_examples(ControlledCorpusSpec(families=2, surface_variants=4))
    review = review_controlled_surface(examples)
    assert review["ok"] is True
    assert review["variant_counts"] == {0: 24, 1: 24, 2: 24, 3: 24}

    first = examples[0]
    facts, hypothesis = first.input.split("\n仮説: ", 1)
    tampered_input = facts + "\n仮説: " + hypothesis.replace(
        "設備00-D1_minus-0", "設備99-D8-9", 1
    )
    tampered = replace(
        first,
        input=tampered_input,
        v2_example=replace(first.v2_example, input=tampered_input),
    )
    tampered_review = review_controlled_surface((tampered, *examples[1:]))
    assert tampered_review["ok"] is False
    assert any(item["kind"] == "entity_binding_mismatch" for item in tampered_review["issues"])


def test_surface_review_can_use_a_narrow_explicit_policy():
    examples = generate_controlled_examples(ControlledCorpusSpec(families=1, surface_variants=2))
    review = review_controlled_surface(
        examples,
        policy=SurfaceReviewPolicy(expected_variants=(0, 1)),
    )
    assert review["ok"] is True
