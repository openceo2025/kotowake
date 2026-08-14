"""Generate and gate the deterministic maintenance controlled corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.adapter import dump_adapted_jsonl
from kotowake.v2.fld.balance import BalancePolicy, audit_split_balance
from kotowake.v2.fld.controlled import (
    CONTROLLED_CONFIG_DEPTHS,
    CONTROLLED_DATASET,
    CONTROLLED_LABELS,
    CONTROLLED_REVISION,
    ControlledCorpusSpec,
    generate_controlled_examples,
)
from kotowake.v2.fld.split import (
    assert_semantic_split_isolated,
    assign_jfld_splits,
    semantic_split_overlap,
    split_jfld_examples,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a gated controlled maintenance corpus"
    )
    parser.add_argument("--families", type=int, default=20)
    parser.add_argument("--surface-variants", type=int, default=2)
    parser.add_argument("--output", required=True, help="adapted JSONL output")
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    spec = ControlledCorpusSpec(
        families=args.families,
        surface_variants=args.surface_variants,
    )
    examples = generate_controlled_examples(spec)
    assignment = assign_jfld_splits(examples)
    assert_semantic_split_isolated(examples, assignment)
    buckets = split_jfld_examples(examples)
    balance = audit_split_balance(
        examples,
        assignment,
        policy=BalancePolicy(
            required_capabilities=tuple(CONTROLLED_CONFIG_DEPTHS),
            required_labels=CONTROLLED_LABELS,
            minimum_per_capability=1,
            minimum_per_label=1,
            minimum_proof_families=2,
            max_proof_dominance=0.8,
        ),
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dump_adapted_jsonl(examples, output)
    split_dir = Path(args.split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in buckets.items():
        dump_adapted_jsonl(rows, split_dir / f"{split}.jsonl")

    overlap = semantic_split_overlap(examples, assignment)
    report = {
        "schema_version": "kotowake-controlled-maintenance.v1",
        "dataset": CONTROLLED_DATASET,
        "revision": CONTROLLED_REVISION,
        "spec": {
            "families": spec.families,
            "surface_variants": spec.surface_variants,
            "configs": dict(CONTROLLED_CONFIG_DEPTHS),
            "labels": list(CONTROLLED_LABELS),
        },
        "counts": {
            "all": len(examples),
            "by_split": {split: len(rows) for split, rows in sorted(buckets.items())},
        },
        "assignment": assignment.to_jsonable(),
        "overlap": overlap,
        "balance": balance,
        "gate": {
            "overlap_ok": not any(overlap.values()),
            "balance_ok": bool(balance["ok"]),
            "status": "pass" if not any(overlap.values()) and balance["ok"] else "fail",
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["gate"], ensure_ascii=False, sort_keys=True))
    return 0 if report["gate"]["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
