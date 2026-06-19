"""Failure bucket reporter for v2 JIR candidates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..jir.parser import JirParseError
from ..v2.pipeline import run_jir_pipeline


BUCKET_CLEAN = "clean"
BUCKET_PARSE = "parse"
BUCKET_VALIDATE = "validate"
BUCKET_LOGIC = "logic"
BUCKET_GROUNDING = "grounding"


@dataclass(frozen=True)
class FailureInput:
    row_id: str
    natural: str
    jir: str


@dataclass(frozen=True)
class FailureItem:
    row_id: str
    bucket: str
    errors: tuple[str, ...]
    natural: str = ""

    @property
    def ok(self) -> bool:
        return self.bucket == BUCKET_CLEAN

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.row_id,
            "bucket": self.bucket,
            "ok": self.ok,
            "errors": list(self.errors),
            "input": self.natural,
        }


@dataclass(frozen=True)
class FailureReport:
    items: tuple[FailureItem, ...]

    @property
    def counts(self) -> Counter[str]:
        return Counter(item.bucket for item in self.items)

    @property
    def ok(self) -> bool:
        return all(item.ok for item in self.items)

    def to_dict(self) -> dict[str, object]:
        counts = self.counts
        return {
            "total": len(self.items),
            "ok": self.ok,
            "counts": {bucket: counts.get(bucket, 0) for bucket in _bucket_order()},
            "items": [item.to_dict() for item in self.items],
        }

    def render(self) -> str:
        counts = self.counts
        lines = [
            "Failure Bucket Report",
            f"total: {len(self.items)}",
            f"ok: {self.ok}",
        ]
        for bucket in _bucket_order():
            lines.append(f"{bucket}: {counts.get(bucket, 0)}")
        failures = [item for item in self.items if not item.ok]
        if failures:
            lines.append("")
            lines.append("Failures:")
            for item in failures:
                error = "; ".join(item.errors)
                lines.append(f"- {item.row_id} [{item.bucket}] {error}")
        return "\n".join(lines)


def build_failure_report(rows: list[FailureInput]) -> FailureReport:
    return FailureReport(tuple(score_failure(row) for row in rows))


def score_failure(row: FailureInput) -> FailureItem:
    try:
        result = run_jir_pipeline(row.jir)
    except JirParseError as e:
        return FailureItem(row.row_id, BUCKET_PARSE, (str(e),), row.natural)
    except Exception as e:
        return FailureItem(row.row_id, BUCKET_LOGIC, (str(e),), row.natural)

    if not result.valid_ok:
        return FailureItem(row.row_id, BUCKET_VALIDATE, result.validation_errors, row.natural)
    if not result.grounded:
        return FailureItem(row.row_id, BUCKET_GROUNDING, result.grounding_errors, row.natural)
    return FailureItem(row.row_id, BUCKET_CLEAN, (), row.natural)


def load_failure_inputs(path: str | Path) -> list[FailureInput]:
    rows: list[FailureInput] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            jir = _first_text(obj, "target_jir", "jir", "predicted_jir")
            if not jir:
                raise ValueError(f"{path}:{line_no}: no JIR field found")
            rows.append(
                FailureInput(
                    row_id=str(obj.get("id") or obj.get("example_id") or line_no),
                    natural=_first_text(obj, "input", "natural"),
                    jir=jir,
                )
            )
    return rows


def _first_text(obj: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = obj.get(key)
        if value is not None:
            return str(value)
    return ""


def _bucket_order() -> tuple[str, ...]:
    return (
        BUCKET_CLEAN,
        BUCKET_PARSE,
        BUCKET_VALIDATE,
        BUCKET_LOGIC,
        BUCKET_GROUNDING,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bucket v2 candidate failures by parse/validate/logic/grounding"
    )
    parser.add_argument("--input", required=True, help="Candidate or v2 JSONL path")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--fail-on-errors", action="store_true")
    args = parser.parse_args(argv)

    report = build_failure_report(load_failure_inputs(args.input))
    if args.format == "json":
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.render())

    return 1 if args.fail_on_errors and not report.ok else 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
