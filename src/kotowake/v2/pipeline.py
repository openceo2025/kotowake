"""Thin vertical slice pipeline for KOTOWAKE v2.

This module is intentionally JIR-first.  Natural language input layers can feed
JIR/AST candidates into this pipeline, while the heavy parser/ranker work stays
outside the symbolic core.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..jir.ast import AstDocument
from ..jir.parser import parse_document
from ..jir.renderer import render_acknowledgement, render_query_result
from ..jir.validator import ERROR, validate
from ..logic.engine import infer
from ..logic.trace_schema import TraceRecord, trace_to_records
from .dataset import LogicResultRecord
from .grounding import check_trace_grounding


@dataclass(frozen=True)
class V2PipelineResult:
    input_jir: str
    ast: AstDocument
    logic_result: LogicResultRecord
    trace: tuple[TraceRecord, ...]
    answer: str
    parse_ok: bool
    valid_ok: bool
    validation_errors: tuple[str, ...] = ()
    grounded: bool = True
    grounding_errors: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "input_jir": self.input_jir,
            "ast": self.ast.to_jsonable(),
            "logic_result": self.logic_result.to_jsonable(),
            "trace": [record.to_jsonable() for record in self.trace],
            "answer": self.answer,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "validation_errors": list(self.validation_errors),
            "grounded": self.grounded,
            "grounding_errors": list(self.grounding_errors),
        }


def run_jir_pipeline(jir_text: str) -> V2PipelineResult:
    doc = parse_document(jir_text)
    issues = validate(doc)
    validation_errors = tuple(str(issue) for issue in issues if issue.level == ERROR)
    valid_ok = not validation_errors

    ast = AstDocument.from_jir(doc)
    facts, rules, priorities = doc.to_logic()
    inference = infer(facts, rules, priorities)

    query_records: list[dict[str, str]] = []
    trace_records: list[TraceRecord] = []
    responses: list[str] = []

    for query in doc.queries:
        query_result = inference.query(query.atom)
        query_records.append(
            {
                "query_id": query.stmt_id,
                "atom": str(query_result.atom),
                "value": str(query_result.value),
            }
        )
        trace_records.extend(trace_to_records(query_result.trace))
        responses.append(
            f"{query.stmt_id} への回答:\n{render_query_result(query_result)}"
        )

    for query in doc.quantified_queries:
        query_result = inference.query_quantified(query.to_logic())
        query_records.append(
            {
                "query_id": query.stmt_id,
                "atom": str(query_result.atom),
                "value": str(query_result.value),
            }
        )
        trace_records.extend(trace_to_records(query_result.trace))
        responses.append(
            f"{query.stmt_id} への回答:\n{render_query_result(query_result)}"
        )

    answer = "\n\n".join(responses) if responses else render_acknowledgement(doc)
    logic_result = LogicResultRecord(tuple(query_records))
    grounding = check_trace_grounding(answer, logic_result, tuple(trace_records))

    return V2PipelineResult(
        input_jir=doc.render(),
        ast=ast,
        logic_result=logic_result,
        trace=tuple(trace_records),
        answer=answer,
        parse_ok=True,
        valid_ok=valid_ok,
        validation_errors=validation_errors,
        grounded=grounding.grounded,
        grounding_errors=grounding.errors,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the KOTOWAKE v2 JIR pipeline")
    parser.add_argument("--jir", help="JIR text. If omitted, stdin is used.")
    parser.add_argument("--jir-file", help="Path to a JIR text file.")
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format.",
    )
    args = parser.parse_args(argv)

    if args.jir_file:
        jir_text = Path(args.jir_file).read_text(encoding="utf-8")
    elif args.jir is not None:
        jir_text = args.jir
    else:
        jir_text = sys.stdin.read()

    result = run_jir_pipeline(jir_text)
    if args.format == "json":
        print(json.dumps(result.to_jsonable(), ensure_ascii=False, indent=2))
    else:
        print(result.answer)

    return 0 if result.parse_ok and result.valid_ok and result.grounded else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
