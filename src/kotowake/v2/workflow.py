"""Reusable QA-to-Trace workflow helpers for examples and docs."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dataset import V2Example, load_jsonl
from .pipeline import V2PipelineResult, run_jir_pipeline


@dataclass(frozen=True)
class QATraceWorkflowResult:
    example: V2Example
    pipeline: V2PipelineResult

    @property
    def ok(self) -> bool:
        return self.pipeline.parse_ok and self.pipeline.valid_ok and self.pipeline.grounded

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example.example_id,
            "input": self.example.input,
            "target_jir": self.example.target_jir,
            "pipeline": self.pipeline.to_jsonable(),
        }

    def render_markdown(self) -> str:
        ast = self.pipeline.ast.to_jsonable()
        logic_result = self.pipeline.logic_result.to_jsonable()
        trace = [record.to_jsonable() for record in self.pipeline.trace]
        return "\n".join(
            [
                f"# QA-to-Trace Workflow: {self.example.example_id}",
                "",
                "## Natural Input",
                "",
                self.example.input,
                "",
                "## JIR",
                "",
                "```text",
                self.pipeline.input_jir,
                "```",
                "",
                "## AST",
                "",
                "```json",
                json.dumps(ast, ensure_ascii=False, indent=2),
                "```",
                "",
                "## Logic Result",
                "",
                "```json",
                json.dumps(logic_result, ensure_ascii=False, indent=2),
                "```",
                "",
                "## Trace",
                "",
                "```json",
                json.dumps(trace, ensure_ascii=False, indent=2),
                "```",
                "",
                "## Answer",
                "",
                "```text",
                self.pipeline.answer,
                "```",
                "",
                "## Gate",
                "",
                f"- parse_ok: {self.pipeline.parse_ok}",
                f"- valid_ok: {self.pipeline.valid_ok}",
                f"- grounded: {self.pipeline.grounded}",
            ]
        )


def run_example_workflow(
    *,
    data_path: str | Path = "examples/v2_golden_phase3_200.jsonl",
    example_id: str = "phase3-l1-001",
) -> QATraceWorkflowResult:
    example = find_example(data_path, example_id)
    return QATraceWorkflowResult(
        example=example,
        pipeline=run_jir_pipeline(example.target_jir),
    )


def find_example(path: str | Path, example_id: str) -> V2Example:
    for example in load_jsonl(path):
        if example.example_id == example_id:
            return example
    raise ValueError(f"example id not found: {example_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render a full natural QA -> JIR -> AST -> logic -> Trace workflow"
    )
    parser.add_argument("--data", default="examples/v2_golden_phase3_200.jsonl")
    parser.add_argument("--example-id", default="phase3-l1-001")
    parser.add_argument("--output", help="Write rendered workflow to a file")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)

    result = run_example_workflow(data_path=args.data, example_id=args.example_id)
    if args.format == "json":
        rendered = json.dumps(result.to_jsonable(), ensure_ascii=False, indent=2)
    else:
        rendered = result.render_markdown()

    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result.ok else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
