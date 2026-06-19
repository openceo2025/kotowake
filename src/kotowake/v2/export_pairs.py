"""Export vetted v2 examples into model-training pair formats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from ..jir.normalize import canonicalize_statement_ids
from ..jir.parser import parse_document
from .dataset import V2Example, load_jsonl


def natural_to_jir_pairs(
    examples: Iterable[V2Example],
    *,
    canonical_ids: bool = True,
) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str]] = []
    for example in examples:
        jir = example.target_jir
        if canonical_ids:
            jir = canonicalize_statement_ids(parse_document(jir)).render()
        rows.append(
            {
                "id": example.example_id,
                "natural": example.input,
                "jir": jir,
            }
        )
    return tuple(rows)


def write_jsonl(rows: Iterable[dict[str, str]], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export v2 examples to training pairs")
    parser.add_argument("--data", required=True, help="v2 JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument(
        "--keep-ids",
        action="store_true",
        help="Keep original statement IDs instead of local canonical IDs",
    )
    args = parser.parse_args(argv)

    examples = load_jsonl(args.data)
    rows = natural_to_jir_pairs(examples, canonical_ids=not args.keep_ids)
    write_jsonl(rows, args.output)
    print(f"exported: {len(rows)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
