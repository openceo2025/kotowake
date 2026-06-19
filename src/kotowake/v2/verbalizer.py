"""Trace-grounded verbalizer utilities for KOTOWAKE v2.

The neural verbalizer is allowed to translate logic results and Trace records
into Japanese text.  It is not allowed to add reasons or conclusions that are
absent from the Trace.  This module provides the data export and verification
gate around such a model.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .dataset import V2Example, load_jsonl
from .grounding import GroundingReport, check_trace_grounding


@dataclass(frozen=True)
class VerbalizerPair:
    example_id: str
    source: str
    answer: str
    input: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "source": self.source,
            "answer": self.answer,
            "input": self.input,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class AnswerCandidate:
    candidate_id: str
    answer: str
    model_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnswerCandidateSet:
    example_id: str
    candidates: tuple[AnswerCandidate, ...]


@dataclass(frozen=True)
class RankedAnswer:
    candidate_id: str
    answer: str
    score: float
    rank: int
    grounded: bool
    exact_match: bool
    model_score: float | None = None
    grounding_errors: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "answer": self.answer,
            "score": self.score,
            "rank": self.rank,
            "grounded": self.grounded,
            "exact_match": self.exact_match,
            "model_score": self.model_score,
            "grounding_errors": list(self.grounding_errors),
        }


@dataclass(frozen=True)
class VerbalizerRanking:
    example_id: str
    ranked: tuple[RankedAnswer, ...]

    @property
    def best(self) -> RankedAnswer | None:
        return self.ranked[0] if self.ranked else None

    def to_jsonable(self, top_k: int | None = None) -> dict[str, Any]:
        ranked = self.ranked[:top_k] if top_k is not None else self.ranked
        best = self.best
        return {
            "id": self.example_id,
            "best_candidate_id": best.candidate_id if best else "",
            "best_answer": best.answer if best else "",
            "best_score": best.score if best else 0.0,
            "ranked": [candidate.to_jsonable() for candidate in ranked],
        }


@dataclass(frozen=True)
class VerbalizerSummary:
    total: int
    top1_grounded: int
    top1_exact_match: int

    def to_jsonable(self) -> dict[str, int]:
        return {
            "total": self.total,
            "top1_grounded": self.top1_grounded,
            "top1_exact_match": self.top1_exact_match,
        }

    def render(self) -> str:
        total = max(self.total, 1)
        return "\n".join(
            [
                f"total: {self.total}",
                f"top1_grounded: {self.top1_grounded}/{self.total} ({self.top1_grounded / total:.1%})",
                f"top1_exact_match: {self.top1_exact_match}/{self.total} ({self.top1_exact_match / total:.1%})",
            ]
        )


def trace_source(example: V2Example, *, source_format: str = "json") -> str:
    """Return the model input for Trace -> answer training."""
    payload = {
        "input": example.input,
        "logic_result": example.logic_result.to_jsonable(),
        "trace": [record.to_jsonable() for record in example.trace],
    }
    if source_format == "json":
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if source_format == "text":
        return _trace_text(payload)
    raise ValueError(f"unknown source_format: {source_format}")


def build_verbalizer_pairs(
    examples: Iterable[V2Example],
    *,
    source_format: str = "json",
) -> tuple[VerbalizerPair, ...]:
    pairs: list[VerbalizerPair] = []
    for example in examples:
        pairs.append(
            VerbalizerPair(
                example_id=example.example_id,
                source=trace_source(example, source_format=source_format),
                answer=example.answer,
                input=example.input,
                metadata={
                    **example.metadata,
                    "task": "trace_to_answer",
                    "source_format": source_format,
                },
            )
        )
    return tuple(pairs)


def write_pairs_jsonl(pairs: Iterable[VerbalizerPair], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair.to_jsonable(), ensure_ascii=False, sort_keys=True) + "\n")


def load_answer_candidate_sets(path: str | Path) -> tuple[AnswerCandidateSet, ...]:
    grouped: dict[str, list[AnswerCandidate]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            for candidate_set in _candidate_sets_from_row(obj, line_no):
                grouped.setdefault(candidate_set.example_id, []).extend(
                    candidate_set.candidates
                )
    return tuple(
        AnswerCandidateSet(example_id, tuple(candidates))
        for example_id, candidates in grouped.items()
    )


def rank_answer_candidates(
    examples: Iterable[V2Example],
    candidate_sets: Iterable[AnswerCandidateSet],
) -> tuple[VerbalizerSummary, tuple[VerbalizerRanking, ...]]:
    example_by_id = {example.example_id: example for example in examples}
    rankings: list[VerbalizerRanking] = []
    for candidate_set in candidate_sets:
        example = example_by_id.get(candidate_set.example_id)
        if example is None:
            continue
        ranked = [
            _score_answer_candidate(example, candidate)
            for candidate in candidate_set.candidates
        ]
        ranked.sort(
            key=lambda item: (
                item.score,
                item.grounded,
                item.exact_match,
                item.model_score if item.model_score is not None else float("-inf"),
            ),
            reverse=True,
        )
        rankings.append(
            VerbalizerRanking(
                candidate_set.example_id,
                tuple(
                    RankedAnswer(
                        candidate_id=item.candidate_id,
                        answer=item.answer,
                        score=item.score,
                        rank=index,
                        grounded=item.grounded,
                        exact_match=item.exact_match,
                        model_score=item.model_score,
                        grounding_errors=item.grounding_errors,
                    )
                    for index, item in enumerate(ranked, start=1)
                ),
            )
        )
    return summarize_rankings(rankings), tuple(rankings)


def summarize_rankings(rankings: Iterable[VerbalizerRanking]) -> VerbalizerSummary:
    items = tuple(rankings)
    best = tuple(item.best for item in items if item.best is not None)
    return VerbalizerSummary(
        total=len(items),
        top1_grounded=sum(item.grounded for item in best),
        top1_exact_match=sum(item.exact_match for item in best),
    )


def write_rankings_jsonl(
    rankings: Iterable[VerbalizerRanking],
    path: str | Path,
    *,
    top_k: int | None = None,
) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for ranking in rankings:
            f.write(
                json.dumps(ranking.to_jsonable(top_k=top_k), ensure_ascii=False, sort_keys=True)
                + "\n"
            )


def _score_answer_candidate(
    example: V2Example,
    candidate: AnswerCandidate,
) -> RankedAnswer:
    report = check_trace_grounding(candidate.answer, example.logic_result, example.trace)
    exact = candidate.answer == example.answer
    score = 0.0
    if report.grounded:
        score += 1000.0
    if exact:
        score += 200.0
    if candidate.model_score is not None:
        score += candidate.model_score
    score -= 0.001 * len(candidate.answer)
    return RankedAnswer(
        candidate_id=candidate.candidate_id,
        answer=candidate.answer,
        score=round(score, 6),
        rank=0,
        grounded=report.grounded,
        exact_match=exact,
        model_score=candidate.model_score,
        grounding_errors=report.errors,
    )


def _candidate_sets_from_row(
    obj: dict[str, Any],
    line_no: int,
) -> tuple[AnswerCandidateSet, ...]:
    example_id = str(obj.get("id") or obj.get("example_id") or f"row-{line_no}")
    if isinstance(obj.get("candidates"), list):
        candidates = tuple(
            _candidate_from_obj(item, f"c{index}")
            for index, item in enumerate(obj["candidates"], start=1)
        )
        return (AnswerCandidateSet(example_id, candidates),)

    return (
        AnswerCandidateSet(
            example_id,
            (
                AnswerCandidate(
                    str(obj.get("candidate_id") or obj.get("candidate") or "c1"),
                    _answer_from_obj(obj),
                    _model_score_from_obj(obj),
                    dict(obj.get("metadata", {})),
                ),
            ),
        ),
    )


def _candidate_from_obj(obj: Any, fallback_id: str) -> AnswerCandidate:
    if isinstance(obj, str):
        return AnswerCandidate(fallback_id, obj)
    if not isinstance(obj, dict):
        raise ValueError("answer candidate must be an object or string")
    return AnswerCandidate(
        str(obj.get("id") or obj.get("candidate_id") or fallback_id),
        _answer_from_obj(obj),
        _model_score_from_obj(obj),
        dict(obj.get("metadata", {})),
    )


def _answer_from_obj(obj: dict[str, Any]) -> str:
    answer = obj.get("answer") or obj.get("generated_answer") or obj.get("text")
    if not answer:
        raise ValueError("answer candidate has no answer/generated_answer/text")
    return str(answer)


def _model_score_from_obj(obj: dict[str, Any]) -> float | None:
    value = obj.get("model_score", obj.get("score", obj.get("logprob")))
    if value is None or value == "":
        return None
    return float(value)


def _trace_text(payload: dict[str, Any]) -> str:
    lines = ["入力:", f"  {payload['input']}", "", "論理結果:"]
    for query in payload["logic_result"].get("queries", []):
        lines.append(
            f"  {query.get('query_id', '')}: {query.get('atom', '')} = {query.get('value', '')}"
        )
    lines.append("")
    lines.append("Trace:")
    for index, record in enumerate(payload["trace"], start=1):
        lines.append(f"  {index}. {record.get('message', '')}")
    return "\n".join(lines)


def _grounding_for_example(example: V2Example) -> GroundingReport:
    return check_trace_grounding(example.answer, example.logic_result, example.trace)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export and evaluate Trace-grounded verbalizer data"
    )
    parser.add_argument("--data", required=True, help="v2 JSONL data path")
    parser.add_argument("--output", help="Write Trace -> answer training pairs JSONL")
    parser.add_argument(
        "--source-format",
        choices=("json", "text"),
        default="json",
        help="Source field format for exported pairs",
    )
    parser.add_argument("--candidates", help="Answer candidate JSONL to evaluate")
    parser.add_argument("--report-output", help="Write ranked candidate report JSONL")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--fail-under-grounded", type=float, default=None)
    args = parser.parse_args(argv)

    examples = load_jsonl(args.data)
    pairs = build_verbalizer_pairs(examples, source_format=args.source_format)
    if args.output:
        write_pairs_jsonl(pairs, args.output)

    if args.candidates:
        candidate_sets = load_answer_candidate_sets(args.candidates)
        summary, rankings = rank_answer_candidates(examples, candidate_sets)
        if args.report_output:
            write_rankings_jsonl(rankings, args.report_output, top_k=args.top_k)
        if args.format == "json":
            print(
                json.dumps(
                    {
                        "summary": summary.to_jsonable(),
                        "items": [
                            ranking.to_jsonable(top_k=args.top_k)
                            for ranking in rankings
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(summary.render())
        grounded_rate = summary.top1_grounded / max(summary.total, 1)
        if (
            args.fail_under_grounded is not None
            and grounded_rate < args.fail_under_grounded
        ):
            return 1
        return 0

    reports = tuple(_grounding_for_example(example) for example in examples)
    grounded = sum(report.grounded for report in reports)
    if args.format == "json":
        print(
            json.dumps(
                {
                    "total": len(examples),
                    "pairs": len(pairs),
                    "grounded": grounded,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"total: {len(examples)}")
        print(f"pairs: {len(pairs)}")
        print(f"grounded: {grounded}/{len(examples)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
