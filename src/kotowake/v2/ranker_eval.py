"""Evaluation report for reviewed parser candidates.

This module connects accepted/reviewed v2 examples with ranker-compatible NN
or baseline candidates.  The scorer remains `v2.ranker`; this layer only makes
the evaluation reproducible and reportable.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dataset import V2Example, load_jsonl
from .ranker import (
    CandidateSet,
    RankingResult,
    RankingSummary,
    load_candidate_sets,
    rank_candidate_sets,
    write_rankings_jsonl,
)


@dataclass(frozen=True)
class RankerEvalItem:
    example_id: str
    input: str
    best_candidate_id: str
    score: float
    parse_ok: bool
    valid_ok: bool
    grounded: bool
    content_match: bool
    logic_result_match: bool
    role_f1: float
    error: str = ""

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "input": self.input,
            "best_candidate_id": self.best_candidate_id,
            "score": self.score,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "grounded": self.grounded,
            "content_match": self.content_match,
            "logic_result_match": self.logic_result_match,
            "role_f1": self.role_f1,
            "error": self.error,
        }


@dataclass(frozen=True)
class RankerEvalReport:
    summary: RankingSummary
    items: tuple[RankerEvalItem, ...]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "summary": self.summary.to_jsonable(),
            "top1_candidate_counts": dict(sorted(self.top1_candidate_counts.items())),
            "items": [item.to_jsonable() for item in self.items],
        }

    @property
    def top1_candidate_counts(self) -> Counter[str]:
        return Counter(item.best_candidate_id for item in self.items)

    def render(self, *, show_failures: int = 5) -> str:
        lines = [
            "Reviewed Candidate Ranker Evaluation",
            "",
            self.summary.render(),
            "",
            "Top-1 candidates:",
        ]
        for candidate_id, count in sorted(self.top1_candidate_counts.items()):
            lines.append(f"- {candidate_id}: {count}")

        failures = [
            item
            for item in self.items
            if not item.content_match
        ][:show_failures]
        if failures:
            lines.extend(["", "Failures:"])
            for item in failures:
                lines.append(
                    f"- {item.example_id}: "
                    f"best={item.best_candidate_id} "
                    f"role_f1={item.role_f1:.3f} "
                    f"valid={item.valid_ok} "
                    f"grounded={item.grounded} "
                    f"error={item.error}"
                )
        return "\n".join(lines)


def build_ranker_eval_report(
    examples: tuple[V2Example, ...],
    candidate_sets: tuple[CandidateSet, ...],
) -> tuple[RankerEvalReport, tuple[RankingResult, ...]]:
    _ = examples  # kept for API symmetry and future coverage grouping
    summary, results = rank_candidate_sets(candidate_sets)
    items: list[RankerEvalItem] = []
    for result in results:
        best = result.best
        if best is None:
            items.append(
                RankerEvalItem(
                    result.example_id,
                    result.input,
                    "",
                    0.0,
                    False,
                    False,
                    False,
                    False,
                    False,
                    0.0,
                    "no candidates",
                )
            )
            continue
        items.append(
            RankerEvalItem(
                result.example_id,
                result.input,
                best.candidate_id,
                best.score,
                best.parse_ok,
                best.valid_ok,
                best.grounded,
                best.content_match,
                best.logic_result_match,
                best.role_f1,
                best.error,
            )
        )
    return RankerEvalReport(summary, tuple(items)), results


def write_ranker_eval_report(
    report: RankerEvalReport,
    path: str | Path,
    *,
    as_json: bool = False,
    show_failures: int = 5,
) -> None:
    rendered = (
        json.dumps(report.to_jsonable(), ensure_ascii=False, indent=2)
        if as_json
        else report.render(show_failures=show_failures)
    )
    Path(path).write_text(rendered + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate ranker output on reviewed v2 parser candidates"
    )
    parser.add_argument("--data", required=True, help="Reviewed v2 JSONL examples")
    parser.add_argument("--candidates", required=True, help="Ranker-compatible JSONL")
    parser.add_argument("--output-ranked", help="Write full ranking JSONL")
    parser.add_argument("--output-report", help="Write report")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--show-failures", type=int, default=5)
    parser.add_argument("--fail-under-top1-content", type=float, default=None)
    parser.add_argument("--fail-under-top1-valid", type=float, default=None)
    args = parser.parse_args(argv)

    examples = tuple(load_jsonl(args.data))
    candidate_sets = load_candidate_sets(args.candidates, examples)
    report, rankings = build_ranker_eval_report(examples, candidate_sets)

    if args.output_ranked:
        write_rankings_jsonl(rankings, args.output_ranked, top_k=args.top_k)
    if args.output_report:
        write_ranker_eval_report(
            report,
            args.output_report,
            as_json=args.format == "json",
            show_failures=args.show_failures,
        )

    if args.format == "json":
        print(json.dumps(report.to_jsonable(), ensure_ascii=False, indent=2))
    else:
        print(report.render(show_failures=args.show_failures))

    total = max(report.summary.total, 1)
    content_rate = report.summary.top1_content_match / total
    valid_rate = report.summary.top1_valid_ok / total
    if (
        args.fail_under_top1_content is not None
        and content_rate < args.fail_under_top1_content
    ):
        return 1
    if args.fail_under_top1_valid is not None and valid_rate < args.fail_under_top1_valid:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
