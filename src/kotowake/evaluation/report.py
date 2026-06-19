"""Capability-split evaluation reports for v2 examples."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .v2 import (
    AstSlotScores,
    EvaluationSummary,
    ExampleEvaluation,
    evaluate_examples,
    load_predictions,
)
from ..v2.dataset import V2Example, load_jsonl


@dataclass(frozen=True)
class CapabilityItem:
    capability: str
    evaluation: ExampleEvaluation

    def to_dict(self) -> dict[str, object]:
        obj = self.evaluation.to_dict()
        obj["capability"] = self.capability
        return obj


@dataclass(frozen=True)
class CapabilityEvaluationReport:
    overall: EvaluationSummary
    by_capability: dict[str, EvaluationSummary]
    items: tuple[CapabilityItem, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "overall": self.overall.to_dict(),
            "by_capability": {
                capability: summary.to_dict()
                for capability, summary in sorted(self.by_capability.items())
            },
            "items": [item.to_dict() for item in self.items],
        }

    def render(self) -> str:
        lines = ["Capability Evaluation Report", "", "Overall:", self.overall.render()]
        if self.by_capability:
            lines.extend(["", "By capability:"])
        for capability, summary in sorted(self.by_capability.items()):
            lines.extend(["", f"[{capability}]", summary.render()])
        return "\n".join(lines)


def build_capability_report(
    examples: list[V2Example],
    predictions: dict[str, str] | None = None,
    *,
    capability_key: str = "capability",
    unlabeled: str = "UNLABELED",
) -> CapabilityEvaluationReport:
    overall, evaluations = evaluate_examples(examples, predictions)
    items = tuple(
        CapabilityItem(
            str(example.metadata.get(capability_key) or unlabeled),
            evaluation,
        )
        for example, evaluation in zip(examples, evaluations, strict=True)
    )

    grouped: dict[str, list[ExampleEvaluation]] = defaultdict(list)
    for item in items:
        grouped[item.capability].append(item.evaluation)

    return CapabilityEvaluationReport(
        overall,
        {
            capability: _summarize(evaluations)
            for capability, evaluations in grouped.items()
        },
        items,
    )


def _summarize(items: list[ExampleEvaluation]) -> EvaluationSummary:
    total = len(items)
    if total == 0:
        return EvaluationSummary(0, 0, 0, 0, 0.0, 0.0, 0.0)
    return EvaluationSummary(
        total=total,
        parse_ok=sum(item.scores.parse_ok for item in items),
        valid_ok=sum(item.scores.valid_ok for item in items),
        content_match=sum(item.scores.content_match for item in items),
        predicate_accuracy=_mean_score(items, "predicate_accuracy"),
        role_f1=_mean_score(items, "role_f1"),
        truth_value_accuracy=_mean_score(items, "truth_value_accuracy"),
    )


def _mean_score(items: list[ExampleEvaluation], field: str) -> float:
    return sum(float(getattr(item.scores, field)) for item in items) / max(len(items), 1)


def failing_items(
    report: CapabilityEvaluationReport,
    *,
    limit: int = 10,
) -> tuple[CapabilityItem, ...]:
    failures = [
        item
        for item in report.items
        if not _is_clean_score(item.evaluation.scores)
    ]
    return tuple(failures[:limit])


def _is_clean_score(scores: AstSlotScores) -> bool:
    return scores.parse_ok and scores.valid_ok and scores.content_match


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render capability-split KOTOWAKE v2 evaluation reports"
    )
    parser.add_argument("--data", required=True, help="v2 JSONL data path")
    parser.add_argument("--predictions", help="JSONL with id and predicted_jir")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--capability-key", default="capability")
    parser.add_argument("--unlabeled", default="UNLABELED")
    parser.add_argument("--show-failures", type=int, default=5)
    args = parser.parse_args(argv)

    examples = load_jsonl(Path(args.data))
    predictions = load_predictions(args.predictions) if args.predictions else None
    report = build_capability_report(
        examples,
        predictions,
        capability_key=args.capability_key,
        unlabeled=args.unlabeled,
    )

    if args.format == "json":
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(report.render())
    failures = failing_items(report, limit=args.show_failures)
    if failures:
        print()
        print("Failures:")
        for item in failures:
            print(
                f"- {item.evaluation.example_id} [{item.capability}]: "
                f"{item.evaluation.scores.to_dict()}"
            )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
