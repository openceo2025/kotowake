"""Export vetted v2 examples into model-training pair formats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

from ..jir.normalize import canonicalize_statement_ids
from ..jir.parser import parse_document
from .dataset import V2Example, load_jsonl


def natural_to_jir_pairs(
    examples: Iterable[V2Example],
    *,
    canonical_ids: bool = True,
    dataset_version: str = "v2",
    split: str = "train",
    split_ratios: tuple[int, int, int] | None = None,
    split_names: tuple[str, str, str] = ("train", "val", "test"),
) -> tuple[dict[str, object], ...]:
    examples = tuple(examples)
    rows: list[dict[str, object]] = []
    for index, example in enumerate(examples):
        jir = example.target_jir
        if canonical_ids:
            jir = canonicalize_statement_ids(parse_document(jir)).render()
        rows.append(
            {
                "id": example.example_id,
                "natural": example.input,
                "jir": jir,
                "split": (
                    _split_for_index(index, len(examples), split_ratios, split_names)
                    if split_ratios is not None
                    else split
                ),
                "dataset_version": dataset_version,
                "capability": example.metadata.get("capability", ""),
                "operator": example.metadata.get("operator", ""),
            }
        )
    return tuple(rows)


def write_jsonl(rows: Iterable[dict[str, object]], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_split_ratios(text: str) -> tuple[int, int, int]:
    parts = tuple(int(part.strip()) for part in text.replace(":", ",").split(","))
    if len(parts) != 3 or any(part < 0 for part in parts) or sum(parts) <= 0:
        raise ValueError("split ratio must have three non-negative parts")
    return parts


def _split_for_index(
    index: int,
    total: int,
    ratios: tuple[int, int, int],
    names: Sequence[str],
) -> str:
    if total <= 0:
        return names[0]
    train_end = (total * ratios[0]) // sum(ratios)
    val_end = train_end + (total * ratios[1]) // sum(ratios)
    if index < train_end:
        return names[0]
    if index < val_end:
        return names[1]
    return names[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export v2 examples to training pairs")
    parser.add_argument("--data", required=True, help="v2 JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument(
        "--keep-ids",
        action="store_true",
        help="Keep original statement IDs instead of local canonical IDs",
    )
    parser.add_argument("--dataset-version", default="v2")
    parser.add_argument("--split", default="train", help="Fixed split label")
    parser.add_argument(
        "--split-ratio",
        help="Deterministic train/val/test ratio, e.g. 80,10,10",
    )
    args = parser.parse_args(argv)

    examples = load_jsonl(args.data)
    rows = natural_to_jir_pairs(
        examples,
        canonical_ids=not args.keep_ids,
        dataset_version=args.dataset_version,
        split=args.split,
        split_ratios=parse_split_ratios(args.split_ratio) if args.split_ratio else None,
    )
    write_jsonl(rows, args.output)
    print(f"exported: {len(rows)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
