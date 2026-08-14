"""Create a semantic-family-held-out split from adapted JFLD JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.adapter import dump_adapted_jsonl, load_adapted_jsonl
from kotowake.v2.fld.split import assign_jfld_splits, semantic_split_overlap, split_jfld_examples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split adapted JFLD rows by semantic family")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)

    examples = load_adapted_jsonl(args.input)
    assignment = assign_jfld_splits(examples)
    buckets = split_jfld_examples(examples)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in buckets.items():
        dump_adapted_jsonl(rows, output_dir / f"{split}.jsonl")
    report = {
        "assignment": assignment.to_jsonable(),
        "overlap": semantic_split_overlap(examples, assignment),
        "sizes": {split: len(rows) for split, rows in buckets.items()},
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["sizes"], ensure_ascii=False, sort_keys=True))
    return 0 if not any(report["overlap"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
