"""Adapt JSONL rows exported from the pinned JFLD dataset viewer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.adapter import adapt_jfld_row, dump_adapted_jsonl
from kotowake.v2.fld.manifest import JFLD_REVISION


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert JFLD JSONL rows to KOTOWAKE JIR/AST/Trace JSONL")
    parser.add_argument("--input", required=True, help="JSONL rows; HF viewer envelopes with a row field are accepted")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--dataset-revision", default=JFLD_REVISION)
    parser.add_argument("--limit", type=int, help="process at most this many non-empty input rows")
    parser.add_argument(
        "--on-error",
        choices=("fail", "quarantine"),
        default="fail",
        help="fail closed (default), or write failed rows to --errors and continue",
    )
    parser.add_argument("--errors", help="JSONL quarantine output; required with --on-error quarantine")
    args = parser.parse_args(argv)
    if args.on_error == "quarantine" and not args.errors:
        parser.error("--errors is required with --on-error quarantine")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    adapted = []
    errors = []
    row_index = 0
    with Path(args.input).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            if args.limit is not None and row_index >= args.limit:
                break
            payload = json.loads(line)
            row = payload.get("row", payload)
            try:
                adapted.append(
                    adapt_jfld_row(
                        row,
                        config=args.config,
                        split=args.split,
                        row_index=row_index,
                        dataset_revision=args.dataset_revision,
                    )
                )
            except Exception as exc:
                if args.on_error == "fail":
                    raise
                errors.append(
                    {
                        "schema_version": "jfld-adapter-quarantine.v1",
                        "dataset_revision": args.dataset_revision,
                        "config": args.config,
                        "split": args.split,
                        "row_index": row_index,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "row": row,
                    }
                )
            row_index += 1
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    dump_adapted_jsonl(adapted, args.output)
    print(f"adapted: {len(adapted)}")
    if args.errors:
        Path(args.errors).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.errors).open("w", encoding="utf-8", newline="\n") as handle:
            for error in errors:
                handle.write(json.dumps(error, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"quarantined: {len(errors)}")
    print(f"output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
