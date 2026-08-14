from kotowake.v2.fld.adapter import adapt_jfld_row
from kotowake.v2.fld.balance import BalancePolicy, audit_split_balance
from kotowake.v2.corpus.splits import SplitAssignment


REVISION = "3dd1d25a00dc0898922d4370c29f761cd63a87e4"


def _example(config, index, label, proofs=()):
    return adapt_jfld_row(
        {
            "facts": "fact",
            "hypothesis": "hypothesis",
            "facts_formula": f"fact1: {{{config}{index}}}{{a}}",
            "hypothesis_formula": f"{{H{config}{index}}}{{a}}",
            "proofs_formula": list(proofs),
            "world_assump_label": label,
        },
        config=config,
        split="validation",
        row_index=index,
        dataset_revision=REVISION,
    )


def _assignment(examples, split_by):
    by_group = {f"g{index}": split_by[example.example_id] for index, example in enumerate(examples)}
    groups = {f"g{index}": (example.example_id,) for index, example in enumerate(examples)}
    return SplitAssignment(
        by_group=by_group,
        by_example=dict(split_by),
        groups=groups,
    )


def test_balance_audit_reports_capabilities_labels_and_proof_shapes():
    examples = (
        _example("D1_minus", 0, "PROVED", ("fact1 -> hypothesis",)),
        _example("D1", 1, "DISPROVED", ("fact1 & fact2 -> intermediate1",)),
        _example("D3", 2, "UNKNOWN", ("fact1 -> hypothesis",)),
        _example("D8", 3, "PROVED", ("fact1 & fact2 -> intermediate1",)),
    )
    assignment = _assignment(examples, {example.example_id: "dev_eval" for example in examples})
    report = audit_split_balance(
        examples,
        assignment,
        policy=BalancePolicy(
            required_capabilities=("D1_minus", "D1", "D3", "D8"),
            required_labels=("PROVED", "DISPROVED", "UNKNOWN"),
            minimum_per_capability=1,
            minimum_per_label=1,
            minimum_proof_families=2,
        ),
        splits=("dev_eval",),
    )
    assert report["ok"] is True
    assert report["splits"]["dev_eval"]["capabilities"] == {
        "D1": 1,
        "D1_minus": 1,
        "D3": 1,
        "D8": 1,
    }
    assert report["splits"]["dev_eval"]["labels"] == {
        "DISPROVED": 1,
        "PROVED": 2,
        "UNKNOWN": 1,
    }
    assert report["splits"]["dev_eval"]["proof_tree_family_count"] == 2
    assert report["group_summary"]["group_count"] == 4
    assert report["group_summary"]["largest_group_size"] == 1


def test_balance_audit_fails_closed_for_missing_capability():
    examples = (_example("D8", 10, "UNKNOWN"),)
    assignment = _assignment(examples, {examples[0].example_id: "dev_eval"})
    report = audit_split_balance(
        examples,
        assignment,
        policy=BalancePolicy(
            required_capabilities=("D1_minus", "D1", "D3", "D8"),
            minimum_per_capability=1,
        ),
        splits=("dev_eval",),
    )
    assert report["ok"] is False
    assert {item["stratum"] for item in report["violations"]} == {"D1", "D1_minus", "D3"}


def test_balance_audit_can_gate_proof_family_dominance():
    examples = tuple(_example("D8", index, "UNKNOWN") for index in range(3))
    assignment = _assignment(examples, {example.example_id: "dev_eval" for example in examples})
    report = audit_split_balance(
        examples,
        assignment,
        policy=BalancePolicy(max_proof_dominance=0.5),
        splits=("dev_eval",),
    )
    assert report["ok"] is False
    assert report["violations"] == [
        {
            "split": "dev_eval",
            "kind": "proof_family_dominance",
            "actual": 1.0,
            "required_max": 0.5,
        }
    ]
