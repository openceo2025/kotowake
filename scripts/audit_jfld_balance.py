"""Audit JFLD development-split balance without moving any rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.adapter import JFLD_LABELS, load_adapted_jsonl
from kotowake.v2.fld.balance import BalancePolicy, audit_split_balance
from kotowake.v2.fld.split import assign_jfld_splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit JFLD split balance while preserving semantic-family isolation"
    )
    parser.add_argument("--input", required=True, help="adapted JFLD JSONL")
    parser.add_argument("--report", required=True, help="output JSON audit path")
    parser.add_argument(
        "--split",
        action="append",
        dest="splits",
        default=None,
        help="split to audit (repeatable; default: dev_tune and dev_eval)",
    )
    parser.add_argument(
        "--required-capability",
        action="append",
        default=[],
        help="capability required in every selected split (repeatable)",
    )
    parser.add_argument(
        "--required-label",
        action="append",
        choices=sorted(JFLD_LABELS),
        default=[],
        help="JFLD label required in every selected split (repeatable)",
    )
    parser.add_argument("--minimum-per-capability", type=int, default=0)
    parser.add_argument("--minimum-per-label", type=int, default=0)
    parser.add_argument("--minimum-proof-families", type=int, default=0)
    parser.add_argument("--max-proof-dominance", type=float, default=None)
    args = parser.parse_args(argv)

    examples = load_adapted_jsonl(args.input)
    assignment = assign_jfld_splits(examples)
    policy = BalancePolicy(
        required_capabilities=tuple(args.required_capability),
        required_labels=tuple(args.required_label),
        minimum_per_capability=args.minimum_per_capability,
        minimum_per_label=args.minimum_per_label,
        minimum_proof_families=args.minimum_proof_families,
        max_proof_dominance=args.max_proof_dominance,
    )
    report = audit_split_balance(
        examples,
        assignment,
        policy=policy,
        splits=tuple(args.splits) if args.splits else ("dev_tune", "dev_eval"),
    )
    payload = {
        "input": str(Path(args.input)),
        "example_count": len(examples),
        "assignment": assignment.to_jsonable(),
        "balance": report,
    }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": report["ok"], "violations": len(report["violations"])}, ensure_ascii=False))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
