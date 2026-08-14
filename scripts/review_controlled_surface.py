"""Run the independent mechanical review for controlled surface variants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.adapter import load_adapted_jsonl
from kotowake.v2.fld.controlled_review import (
    SurfaceReviewPolicy,
    review_controlled_surface,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review controlled Japanese surface variants")
    parser.add_argument("--input", required=True, help="adapted controlled JSONL")
    parser.add_argument("--report", required=True)
    parser.add_argument(
        "--expected-variant",
        action="append",
        type=int,
        dest="expected_variants",
        default=None,
        help="variant number required in every semantic group (repeatable; default 0..3)",
    )
    args = parser.parse_args(argv)
    policy = SurfaceReviewPolicy(
        expected_variants=tuple(args.expected_variants)
        if args.expected_variants is not None
        else (0, 1, 2, 3)
    )
    examples = load_adapted_jsonl(args.input)
    review = review_controlled_surface(examples, policy=policy)
    report = {
        "input": str(Path(args.input)),
        "review": review,
    }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": review["ok"], "issues": len(review["issues"])}, ensure_ascii=False))
    return 0 if review["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
