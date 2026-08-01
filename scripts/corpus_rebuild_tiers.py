"""Rebuild corpus tiers into a fresh, versioned artifact.

Example::

    python3 scripts/corpus_rebuild_tiers.py \
      --records data/corpus/judged.jsonl \
      --output data/corpus/judged_tierfix_v1.jsonl \
      --report data/corpus/judged_tierfix_v1.report.json

The input and any existing output are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.migrate import read_records, write_records
from kotowake.v2.corpus.rebuild import (
    rebuild_tiers,
    read_frozen_ast_families_from_seal,
)


def _require_fresh_target(
    parser: argparse.ArgumentParser,
    path: Path,
    *,
    label: str,
    forbidden: tuple[Path, ...],
) -> None:
    resolved = path.resolve()
    if any(resolved == other.resolve() for other in forbidden):
        parser.error(f"{label} must not overwrite an input or another artifact: {path}")
    if path.exists():
        parser.error(f"{label} already exists; choose a new versioned path: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-run corpus gates and write a new versioned candidate artifact"
    )
    parser.add_argument("--records", default="data/corpus/judged.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", default="")
    parser.add_argument(
        "--frozen-seal",
        default="docs/reports/v2-eval-phaseA-seal.json",
        help="hash-only frozen boundary used for AST-family leak prevention",
    )
    args = parser.parse_args(argv)

    source = Path(args.records)
    output = Path(args.output)
    report = Path(args.report) if args.report else None
    if not source.is_file():
        parser.error(f"records file does not exist: {source}")
    _require_fresh_target(parser, output, label="output", forbidden=(source,))
    if report is not None:
        _require_fresh_target(
            parser, report, label="report", forbidden=(source, output)
        )

    records = read_records(source)
    frozen_families = read_frozen_ast_families_from_seal(Path(args.frozen_seal))
    result = rebuild_tiers(records, frozen_ast_family_ids=frozen_families)

    write_records(result.records, output)
    payload = {
        "source": str(source),
        "output": str(output),
        **result.summary.to_jsonable(),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
