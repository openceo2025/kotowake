from collections import Counter

from kotowake.v2.fld.balance import BalancePolicy, audit_split_balance
from kotowake.v2.fld.controlled import (
    CONTROLLED_CONFIG_DEPTHS,
    CONTROLLED_LABELS,
    ControlledCorpusSpec,
    generate_controlled_examples,
)
from kotowake.v2.fld.split import assign_jfld_splits, semantic_split_overlap


def _policy():
    return BalancePolicy(
        required_capabilities=tuple(CONTROLLED_CONFIG_DEPTHS),
        required_labels=CONTROLLED_LABELS,
        minimum_per_capability=1,
        minimum_per_label=1,
        minimum_proof_families=2,
        max_proof_dominance=0.8,
    )


def test_controlled_generator_has_explicit_depth_and_label_coverage():
    examples = generate_controlled_examples()
    assert len(examples) == 20 * 4 * 3 * 2
    assert len({example.example_id for example in examples}) == len(examples)
    assert not any(example.conversion_issues for example in examples)
    assert Counter(example.config for example in examples) == {
        "D1": 120,
        "D1_minus": 120,
        "D3": 120,
        "D8": 120,
    }
    assert Counter(example.label for example in examples) == {
        "PROVED": 160,
        "DISPROVED": 160,
        "UNKNOWN": 160,
    }


def test_controlled_generator_passes_isolation_and_balance_gate():
    examples = generate_controlled_examples(ControlledCorpusSpec(families=20, surface_variants=2))
    assignment = assign_jfld_splits(examples)
    assert not any(semantic_split_overlap(examples, assignment).values())
    report = audit_split_balance(examples, assignment, policy=_policy())
    assert report["ok"] is True
    for split in ("dev_tune", "dev_eval"):
        assert report["splits"][split]["size"] == 72
        assert report["splits"][split]["capabilities"] == {
            "D1": 18,
            "D1_minus": 18,
            "D3": 18,
            "D8": 18,
        }
        assert report["splits"][split]["labels"] == {
            "DISPROVED": 24,
            "PROVED": 24,
            "UNKNOWN": 24,
        }
