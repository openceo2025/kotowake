from kotowake.v2.fld.adapter import adapt_jfld_row
from kotowake.v2.fld.split import (
    assign_jfld_splits,
    semantic_split_overlap,
    split_jfld_examples,
)


REVISION = "3dd1d25a00dc0898922d4370c29f761cd63a87e4"


def _example(config, split, index, facts, hypothesis, label):
    return adapt_jfld_row(
        {
            "facts": facts,
            "hypothesis": hypothesis,
            "facts_formula": f"fact1: {facts}",
            "hypothesis_formula": hypothesis,
            "proofs_formula": [],
            "world_assump_label": label,
        },
        config=config,
        split=split,
        row_index=index,
        dataset_revision=REVISION,
    )


def test_jfld_test_rows_are_frozen_and_family_overlap_is_zero():
    examples = (
        _example("D1_minus", "train", 0, "{A}{a}", "{A}{a}", "PROVED"),
        _example("D3", "validation", 1, "{B}{a}", "{C}{a}", "UNKNOWN"),
        # Same semantic family as the first row: the complete group must be
        # frozen, including the non-test member if one exists.
        _example("D1", "test", 2, "{A}{a}", "{A}{a}", "PROVED"),
    )
    assignment = assign_jfld_splits(examples)
    assert assignment.split_of(examples[2].example_id) == "frozen_eval"
    assert semantic_split_overlap(examples, assignment) == {
        "train|dev_eval": {},
        "train|frozen_eval": {},
        "dev_eval|frozen_eval": {},
    }


def test_jfld_split_is_deterministic_and_keeps_rows_together():
    examples = (
        _example("D1_minus", "train", 3, "{A}{a} -> {B}{a}", "{B}{a}", "PROVED"),
        _example("D1_minus", "train", 4, "{A}{a} -> {B}{a}", "{B}{a}", "PROVED"),
        _example("D8", "validation", 5, "{D}{a} & {E}{a}", "{F}{a}", "UNKNOWN"),
    )
    first = assign_jfld_splits(examples)
    second = assign_jfld_splits(tuple(reversed(examples)))
    assert first.by_example == second.by_example
    buckets = split_jfld_examples(examples)
    assert sum(len(rows) for rows in buckets.values()) == len(examples)
    assert len({first.split_of(example.example_id) for example in examples[:2]}) == 1
