"""Tiny natural-Japanese to JIR baseline.

This is intentionally small and CPU-only.  It provides a reproducible baseline
before expensive neural parser work:

1. "Train" by memorizing natural input -> target JIR pairs.
2. Predict exact seen inputs from memory.
3. Fall back to the deterministic rule bridge for unseen inputs.
4. Score predictions with the v2 AST slot evaluator.

The point is not to win; it is to give later NN/ranker experiments a stable
floor and a reportable failure list.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..evaluation.v2 import EvaluationSummary, ExampleEvaluation, evaluate_examples
from ..nlp.converter import natural_to_jir_result
from ..v2.dataset import V2Example, load_jsonl


@dataclass(frozen=True)
class BaselinePrediction:
    example_id: str
    input: str
    predicted_jir: str
    source: str
    error: str = ""

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "candidate_id": self.source,
            "input": self.input,
            "predicted_jir": self.predicted_jir,
            "source": self.source,
            "error": self.error,
        }


@dataclass(frozen=True)
class BaselineReport:
    train_total: int
    eval_total: int
    summary: EvaluationSummary
    predictions: tuple[BaselinePrediction, ...]
    evaluations: tuple[ExampleEvaluation, ...]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "train_total": self.train_total,
            "eval_total": self.eval_total,
            "summary": self.summary.to_dict(),
            "predictions": [item.to_jsonable() for item in self.predictions],
            "items": [item.to_dict() for item in self.evaluations],
        }

    def render(self, *, show_failures: int = 5) -> str:
        lines = [
            "Tiny Natural-to-JIR Baseline Report",
            "",
            f"train_total: {self.train_total}",
            f"eval_total: {self.eval_total}",
            "",
            self.summary.render(),
        ]
        failures = [
            item
            for item in self.evaluations
            if not item.scores.content_match
        ][:show_failures]
        if failures:
            lines.extend(["", "Failures:"])
            for item in failures:
                prediction = self.prediction_by_id[item.example_id]
                lines.append(
                    f"- {item.example_id}: "
                    f"source={prediction.source} "
                    f"predicate={item.scores.predicate_accuracy:.3f} "
                    f"role_f1={item.scores.role_f1:.3f} "
                    f"truth={item.scores.truth_value_accuracy:.3f} "
                    f"error={item.scores.error or prediction.error}"
                )
        return "\n".join(lines)

    @property
    def prediction_by_id(self) -> dict[str, BaselinePrediction]:
        return {item.example_id: item for item in self.predictions}


class MemoryRuleBridgeBaseline:
    """Exact-memory baseline with rule-bridge fallback."""

    def __init__(self) -> None:
        self._memory: dict[str, str] = {}

    def fit(self, examples: Iterable[V2Example]) -> None:
        for example in examples:
            self._memory[_normalize_input(example.input)] = example.target_jir

    def predict(self, example: V2Example) -> BaselinePrediction:
        key = _normalize_input(example.input)
        if key in self._memory:
            return BaselinePrediction(
                example.example_id,
                example.input,
                self._memory[key],
                "memory",
            )

        try:
            result = natural_to_jir_result(example.input)
        except Exception as e:
            return BaselinePrediction(
                example.example_id,
                example.input,
                f"# rule_bridge_error: {e}",
                "rule_bridge_error",
                str(e),
            )
        return BaselinePrediction(
            example.example_id,
            example.input,
            result.jir,
            "rule_bridge",
        )


def run_baseline(
    examples: Iterable[V2Example],
    *,
    train_ratio: float = 0.2,
) -> BaselineReport:
    items = list(examples)
    train, eval_items = split_examples(items, train_ratio=train_ratio)
    model = MemoryRuleBridgeBaseline()
    model.fit(train)
    predictions = tuple(model.predict(example) for example in eval_items)
    prediction_map = {
        prediction.example_id: prediction.predicted_jir
        for prediction in predictions
    }
    summary, evaluations = evaluate_examples(eval_items, prediction_map)
    return BaselineReport(
        len(train),
        len(eval_items),
        summary,
        predictions,
        evaluations,
    )


def split_examples(
    examples: list[V2Example],
    *,
    train_ratio: float = 0.2,
) -> tuple[list[V2Example], list[V2Example]]:
    """Split examples, honoring metadata['split'] when present."""
    by_split: dict[str, list[V2Example]] = {"train": [], "eval": []}
    saw_split = False
    for example in examples:
        split = str(example.metadata.get("split", "")).lower()
        if split:
            saw_split = True
        if split == "train":
            by_split["train"].append(example)
        elif split in {"val", "valid", "validation", "test", "eval"}:
            by_split["eval"].append(example)

    if saw_split and by_split["eval"]:
        return by_split["train"], by_split["eval"]

    if not examples:
        return [], []
    train_count = int(len(examples) * train_ratio)
    if len(examples) > 1:
        train_count = min(max(train_count, 1), len(examples) - 1)
    else:
        train_count = 0
    return examples[:train_count], examples[train_count:]


def write_predictions_jsonl(
    predictions: Iterable[BaselinePrediction],
    path: str | Path,
) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for prediction in predictions:
            f.write(
                json.dumps(
                    prediction.to_jsonable(),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def _normalize_input(text: str) -> str:
    return "".join(text.split())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a tiny natural-Japanese to JIR baseline"
    )
    parser.add_argument("--data", required=True, help="v2 JSONL examples")
    parser.add_argument("--train-ratio", type=float, default=0.2)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--output-report", help="Write rendered report text")
    parser.add_argument("--output-predictions", help="Write prediction JSONL")
    parser.add_argument("--show-failures", type=int, default=5)
    args = parser.parse_args(argv)

    report = run_baseline(
        load_jsonl(args.data),
        train_ratio=args.train_ratio,
    )

    if args.output_predictions:
        write_predictions_jsonl(report.predictions, args.output_predictions)

    if args.format == "json":
        rendered = json.dumps(report.to_jsonable(), ensure_ascii=False, indent=2)
    else:
        rendered = report.render(show_failures=args.show_failures)

    if args.output_report:
        Path(args.output_report).write_text(
            report.render(show_failures=args.show_failures) + "\n",
            encoding="utf-8",
        )

    print(rendered)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
