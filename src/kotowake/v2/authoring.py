"""Authoring helpers for v2 training/evaluation examples.

This module is the gate between hand-written or LLM-assisted candidate data and
the committed v2 JSONL format.  Every accepted example must pass:

- JIR parser
- JIR validator
- AST conversion
- logic execution
- Trace-grounded deterministic rendering
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .dataset import V2Example, dump_jsonl
from .pipeline import run_jir_pipeline


@dataclass(frozen=True)
class AuthoringCase:
    example_id: str
    input: str
    target_jir: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuthoringReport:
    example_id: str
    ok: bool
    errors: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "ok": self.ok,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class AuthoringResult:
    examples: tuple[V2Example, ...]
    reports: tuple[AuthoringReport, ...]

    @property
    def ok(self) -> bool:
        return all(report.ok for report in self.reports)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "total": len(self.reports),
            "accepted": len(self.examples),
            "rejected": len(self.reports) - len(self.examples),
            "ok": self.ok,
            "reports": [report.to_jsonable() for report in self.reports],
        }


SEED_CASES: tuple[AuthoringCase, ...] = (
    AuthoringCase(
        "seed-fact-001",
        "太郎が花子に本を渡した。",
        "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真",
        {"capability": "L0", "task": "natural_to_jir"},
    ),
    AuthoringCase(
        "seed-negation-001",
        "太郎が花子に本を渡したわけではない。",
        "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 偽",
        {"capability": "L0", "operator": "NOT"},
    ),
    AuthoringCase(
        "seed-unknown-001",
        "太郎が花子に本を渡したとは限らない。",
        "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 不明",
        {"capability": "L0", "operator": "UNKNOWN"},
    ),
    AuthoringCase(
        "seed-rule-001",
        "雨が降るならば試合を中止する。今回は雨が降っている。試合は中止か？",
        "\n".join(
            [
                "規則 R1: もし 雨が降る() = 真 ならば 中止(対象=試合) = 真",
                "事実 F1: 雨が降る() = 真",
                "質問 Q1: 中止(対象=試合) = ?",
            ]
        ),
        {"capability": "L1", "operator": "IF_THEN"},
    ),
    AuthoringCase(
        "seed-exception-001",
        "仕様変更がなければ納期短縮は可能。ただし部品納入が遅れた場合は不可能。今回は仕様変更はなく、部品納入は遅れている。",
        "\n".join(
            [
                "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真",
                "例外 R2: もし 遅延(対象=部品納入) = 真 ならば 納期短縮(可能) = 偽",
                "事実 F1: 仕様変更() = 偽",
                "事実 F2: 遅延(対象=部品納入) = 真",
                "質問 Q1: 納期短縮(可能) = ?",
            ]
        ),
        {"capability": "L2", "operator": "EXCEPT"},
    ),
    AuthoringCase(
        "seed-priority-001",
        "通常は承認済なら公開できる。ただし機密なら公開できない。例外規則を優先する。",
        "\n".join(
            [
                "規則 R1: もし 承認済(対象=資料) = 真 ならば 公開(対象=資料, 可能) = 真",
                "規則 R2: もし 機密(対象=資料) = 真 ならば 公開(対象=資料, 可能) = 偽",
                "優先: R2 > R1",
                "事実 F1: 承認済(対象=資料) = 真",
                "事実 F2: 機密(対象=資料) = 真",
                "質問 Q1: 公開(対象=資料, 可能) = ?",
            ]
        ),
        {"capability": "L2", "operator": "PRIORITY"},
    ),
    AuthoringCase(
        "seed-missing-001",
        "仕様変更がなければ納期短縮は可能。今回は可能か？",
        "\n".join(
            [
                "規則 R1: もし 仕様変更() = 偽 ならば 納期短縮(可能) = 真",
                "質問 Q1: 納期短縮(可能) = ?",
            ]
        ),
        {"capability": "L1", "task": "missing_premise"},
    ),
    AuthoringCase(
        "seed-variable-001",
        "人間なら死ぬ。ソクラテスは人間である。ソクラテスは死ぬか？",
        "\n".join(
            [
                "規則 R1: もし 人間(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真",
                "事実 F1: 人間(主体=ソクラテス) = 真",
                "質問 Q1: 死ぬ(主体=ソクラテス) = ?",
            ]
        ),
        {"capability": "L3", "operator": "FOR_ALL"},
    ),
)


def build_example(case: AuthoringCase) -> tuple[V2Example | None, AuthoringReport]:
    errors: list[str] = []
    try:
        result = run_jir_pipeline(case.target_jir)
    except Exception as e:
        return None, AuthoringReport(case.example_id, False, (f"pipeline_error: {e}",))

    if not result.valid_ok:
        errors.extend(result.validation_errors)
    if not result.grounded:
        errors.extend(result.grounding_errors)

    if errors:
        return None, AuthoringReport(case.example_id, False, tuple(errors))

    metadata = {
        **case.metadata,
        "parse_ok": result.parse_ok,
        "valid_ok": result.valid_ok,
        "grounded": result.grounded,
    }
    example = V2Example(
        example_id=case.example_id,
        input=case.input,
        target_jir=result.input_jir,
        target_ast=result.ast,
        logic_result=result.logic_result,
        trace=result.trace,
        answer=result.answer,
        metadata=metadata,
    )
    return example, AuthoringReport(case.example_id, True)


def build_examples(cases: Iterable[AuthoringCase]) -> AuthoringResult:
    examples: list[V2Example] = []
    reports: list[AuthoringReport] = []
    for case in cases:
        example, report = build_example(case)
        if example is not None:
            examples.append(example)
        reports.append(report)
    return AuthoringResult(tuple(examples), tuple(reports))


def load_cases_jsonl(path: str | Path) -> tuple[AuthoringCase, ...]:
    cases: list[AuthoringCase] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            try:
                example_id = str(obj.get("id") or obj["example_id"])
                natural = str(obj.get("input") or obj["natural"])
                target_jir = str(obj.get("target_jir") or obj["jir"])
            except KeyError as e:
                raise ValueError(f"{path}:{line_no}: missing field: {e}") from e
            cases.append(
                AuthoringCase(
                    example_id=example_id,
                    input=natural,
                    target_jir=target_jir,
                    metadata=dict(obj.get("metadata", {})),
                )
            )
    return tuple(cases)


def preset_cases(name: str) -> tuple[AuthoringCase, ...]:
    if name == "seed":
        return SEED_CASES
    raise ValueError(f"unknown preset: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build vetted KOTOWAKE v2 JSONL examples")
    parser.add_argument("--preset", default="seed", choices=("seed",))
    parser.add_argument(
        "--input",
        help="Candidate JSONL with id/input/target_jir or example_id/natural/jir",
    )
    parser.add_argument("--output", help="Path to write accepted examples as JSONL")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--fail-on-reject", action="store_true")
    args = parser.parse_args(argv)

    cases = load_cases_jsonl(args.input) if args.input else preset_cases(args.preset)
    if args.limit is not None:
        cases = cases[: args.limit]
    result = build_examples(cases)

    if args.output:
        dump_jsonl(result.examples, Path(args.output))

    if args.format == "json":
        print(json.dumps(result.to_jsonable(), ensure_ascii=False, indent=2))
    else:
        summary = result.to_jsonable()
        print(f"total: {summary['total']}")
        print(f"accepted: {summary['accepted']}")
        print(f"rejected: {summary['rejected']}")
        for report in result.reports:
            if report.ok:
                continue
            print()
            print(f"--- {report.example_id} ---")
            for error in report.errors:
                print(error)

    if args.fail_on_reject and not result.ok:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
