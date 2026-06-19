"""Deterministic Trace-to-answer verbalizer baseline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .dataset import V2Example, load_jsonl
from .verbalizer import (
    AnswerCandidate,
    AnswerCandidateSet,
    VerbalizerRanking,
    VerbalizerSummary,
    rank_answer_candidates,
    write_rankings_jsonl,
)


@dataclass(frozen=True)
class VerbalizerBaselineReport:
    summary: VerbalizerSummary
    rankings: tuple[VerbalizerRanking, ...]

    def to_jsonable(self, *, top_k: int | None = None) -> dict[str, Any]:
        return {
            "summary": self.summary.to_jsonable(),
            "top1_candidate_counts": dict(sorted(self.top1_candidate_counts.items())),
            "items": [ranking.to_jsonable(top_k=top_k) for ranking in self.rankings],
        }

    @property
    def top1_candidate_counts(self) -> Counter[str]:
        return Counter(
            ranking.best.candidate_id
            for ranking in self.rankings
            if ranking.best is not None
        )

    def render(self, *, show_failures: int = 5) -> str:
        lines = [
            "Trace-Grounded Verbalizer Baseline Report",
            "",
            self.summary.render(),
            "",
            "Top-1 candidates:",
        ]
        for candidate_id, count in sorted(self.top1_candidate_counts.items()):
            lines.append(f"- {candidate_id}: {count}")
        failures = [
            ranking
            for ranking in self.rankings
            if ranking.best is not None and not ranking.best.grounded
        ][:show_failures]
        if failures:
            lines.extend(["", "Ungrounded failures:"])
            for ranking in failures:
                best = ranking.best
                if best is None:
                    continue
                lines.append(
                    f"- {ranking.example_id}: "
                    f"best={best.candidate_id} "
                    f"errors={'; '.join(best.grounding_errors)}"
                )
        return "\n".join(lines)


def render_trace_baseline_answer(example: V2Example) -> str:
    """Render an answer using only logic_result and trace records."""
    if not example.logic_result.queries:
        return "登録: なし"

    blocks: list[str] = []
    for query in example.logic_result.queries:
        atom = query.get("atom", "")
        value = query.get("value", "")
        query_id = query.get("query_id", "")
        lines = [
            f"{query_id} への回答:",
            "結論:",
            f"  {atom} = {value}",
        ]
        if example.trace:
            lines.extend(["", "根拠:"])
            for index, record in enumerate(example.trace, start=1):
                if record.message:
                    lines.append(f"  {index}. {record.message}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_baseline_answer_candidate_sets(
    examples: Iterable[V2Example],
    *,
    queries_only: bool = False,
) -> tuple[AnswerCandidateSet, ...]:
    candidate_sets: list[AnswerCandidateSet] = []
    for example in examples:
        if queries_only and not example.logic_result.queries:
            continue
        candidate_sets.append(
            AnswerCandidateSet(
                example.example_id,
                (
                    AnswerCandidate(
                        "trace-baseline",
                        render_trace_baseline_answer(example),
                        model_score=0.0,
                    ),
                ),
            )
        )
    return tuple(candidate_sets)


def run_verbalizer_baseline(
    examples: Iterable[V2Example],
    *,
    queries_only: bool = False,
) -> VerbalizerBaselineReport:
    items = tuple(examples)
    candidate_sets = build_baseline_answer_candidate_sets(
        items,
        queries_only=queries_only,
    )
    summary, rankings = rank_answer_candidates(items, candidate_sets)
    return VerbalizerBaselineReport(summary, rankings)


def write_answer_candidates_jsonl(
    candidate_sets: Iterable[AnswerCandidateSet],
    path: str | Path,
) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for candidate_set in candidate_sets:
            f.write(
                json.dumps(
                    {
                        "id": candidate_set.example_id,
                        "candidates": [
                            {
                                "id": candidate.candidate_id,
                                "answer": candidate.answer,
                                "model_score": candidate.model_score,
                            }
                            for candidate in candidate_set.candidates
                        ],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def write_report(
    report: VerbalizerBaselineReport,
    path: str | Path,
    *,
    as_json: bool = False,
    show_failures: int = 5,
    top_k: int | None = None,
) -> None:
    rendered = (
        json.dumps(report.to_jsonable(top_k=top_k), ensure_ascii=False, indent=2)
        if as_json
        else report.render(show_failures=show_failures)
    )
    Path(path).write_text(rendered + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic Trace-grounded verbalizer baseline"
    )
    parser.add_argument("--data", required=True, help="v2 JSONL examples")
    parser.add_argument("--queries-only", action="store_true")
    parser.add_argument("--output-candidates", help="Write answer candidates JSONL")
    parser.add_argument("--output-ranked", help="Write ranked answer JSONL")
    parser.add_argument("--output-report", help="Write report")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--show-failures", type=int, default=5)
    parser.add_argument("--fail-under-grounded", type=float, default=None)
    args = parser.parse_args(argv)

    examples = tuple(load_jsonl(args.data))
    candidate_sets = build_baseline_answer_candidate_sets(
        examples,
        queries_only=args.queries_only,
    )
    summary, rankings = rank_answer_candidates(examples, candidate_sets)
    report = VerbalizerBaselineReport(summary, rankings)

    if args.output_candidates:
        write_answer_candidates_jsonl(candidate_sets, args.output_candidates)
    if args.output_ranked:
        write_rankings_jsonl(rankings, args.output_ranked, top_k=args.top_k)
    if args.output_report:
        write_report(
            report,
            args.output_report,
            as_json=args.format == "json",
            show_failures=args.show_failures,
            top_k=args.top_k,
        )

    if args.format == "json":
        print(json.dumps(report.to_jsonable(top_k=args.top_k), ensure_ascii=False, indent=2))
    else:
        print(report.render(show_failures=args.show_failures))

    grounded_rate = summary.top1_grounded / max(summary.total, 1)
    if (
        args.fail_under_grounded is not None
        and grounded_rate < args.fail_under_grounded
    ):
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
