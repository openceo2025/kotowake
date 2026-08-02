"""v2 evaluation metrics.

These metrics intentionally avoid raw token loss.  They compare canonical AST
content and individual logical slots so progress is visible before full exact
logical equivalence is achieved.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..jir.ast import AstAtom, AstDocument, AstLiteral
from ..jir.parser import JirParseError
from ..jir.validator import ERROR, validate
from ..v2.dataset import V2Example, load_jsonl
from .semantic_key import semantic_key


@dataclass(frozen=True)
class AstSlotScores:
    parse_ok: bool
    valid_ok: bool
    content_match: bool
    predicate_accuracy: float
    role_f1: float
    truth_value_accuracy: float
    expected_literals: int
    predicted_literals: int
    error: str = ""

    def to_dict(self) -> dict[str, float | int | bool | str]:
        return {
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "content_match": self.content_match,
            "predicate_accuracy": self.predicate_accuracy,
            "role_f1": self.role_f1,
            "truth_value_accuracy": self.truth_value_accuracy,
            "expected_literals": self.expected_literals,
            "predicted_literals": self.predicted_literals,
            "error": self.error,
        }


@dataclass(frozen=True)
class EvaluationSummary:
    total: int
    parse_ok: int
    valid_ok: int
    content_match: int
    predicate_accuracy: float
    role_f1: float
    truth_value_accuracy: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "total": self.total,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "content_match": self.content_match,
            "predicate_accuracy": self.predicate_accuracy,
            "role_f1": self.role_f1,
            "truth_value_accuracy": self.truth_value_accuracy,
        }

    def render(self) -> str:
        total = max(self.total, 1)
        return "\n".join(
            [
                f"total: {self.total}",
                f"parse_ok: {self.parse_ok}/{self.total} ({self.parse_ok / total:.1%})",
                f"valid_ok: {self.valid_ok}/{self.total} ({self.valid_ok / total:.1%})",
                f"content_match: {self.content_match}/{self.total} ({self.content_match / total:.1%})",
                f"predicate_accuracy: {self.predicate_accuracy:.3f}",
                f"role_f1: {self.role_f1:.3f}",
                f"truth_value_accuracy: {self.truth_value_accuracy:.3f}",
            ]
        )


@dataclass(frozen=True)
class ExampleEvaluation:
    example_id: str
    input: str
    scores: AstSlotScores

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.example_id,
            "input": self.input,
            "scores": self.scores.to_dict(),
        }


def evaluate_jir_prediction(expected_jir: str, predicted_jir: str) -> AstSlotScores:
    try:
        expected = AstDocument.from_jir_text(expected_jir)
    except Exception as e:
        return _empty_scores(f"expected_parse_error: {e}")

    try:
        predicted_doc = _parse_doc_for_validation(predicted_jir)
        predicted = AstDocument.from_jir(predicted_doc)
    except JirParseError as e:
        return _scores_against_expected(expected, None, False, False, str(e))
    except Exception as e:
        return _scores_against_expected(expected, None, False, False, str(e))

    validation_issues = validate(predicted_doc)
    valid_ok = not any(issue.level == ERROR for issue in validation_issues)
    error = "; ".join(str(issue) for issue in validation_issues if issue.level == ERROR)
    return _scores_against_expected(expected, predicted, True, valid_ok, error)


def evaluate_examples(
    examples: Iterable[V2Example],
    predictions: dict[str, str] | None = None,
) -> tuple[EvaluationSummary, tuple[ExampleEvaluation, ...]]:
    items: list[ExampleEvaluation] = []
    for index, example in enumerate(examples, start=1):
        example_id = example.example_id or str(index)
        predicted_jir = (
            predictions.get(example_id, "") if predictions is not None else example.target_jir
        )
        if not predicted_jir:
            scores = _scores_against_expected(
                example.target_ast,
                None,
                False,
                False,
                "missing prediction",
            )
        else:
            scores = evaluate_jir_prediction(example.target_jir, predicted_jir)
        items.append(ExampleEvaluation(example_id, example.input, scores))

    summary = _summarize(items)
    return summary, tuple(items)


def load_predictions(path: str | Path) -> dict[str, str]:
    predictions: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            example_id = str(obj.get("id", ""))
            predicted_jir = str(obj.get("predicted_jir", obj.get("jir", "")))
            if not example_id:
                raise ValueError(f"{path}:{line_no}: prediction row has no id")
            predictions[example_id] = predicted_jir
    return predictions


def _parse_doc_for_validation(text: str):
    from ..jir.parser import parse_document

    return parse_document(text)


def _summarize(items: list[ExampleEvaluation]) -> EvaluationSummary:
    total = len(items)
    if total == 0:
        return EvaluationSummary(0, 0, 0, 0, 0.0, 0.0, 0.0)

    return EvaluationSummary(
        total=total,
        parse_ok=sum(item.scores.parse_ok for item in items),
        valid_ok=sum(item.scores.valid_ok for item in items),
        content_match=sum(item.scores.content_match for item in items),
        predicate_accuracy=sum(item.scores.predicate_accuracy for item in items) / total,
        role_f1=sum(item.scores.role_f1 for item in items) / total,
        truth_value_accuracy=sum(item.scores.truth_value_accuracy for item in items) / total,
    )


def _scores_against_expected(
    expected: AstDocument,
    predicted: AstDocument | None,
    parse_ok: bool,
    valid_ok: bool,
    error: str,
) -> AstSlotScores:
    expected_literals = _flatten_literals(expected)
    predicted_literals = _flatten_literals(predicted) if predicted is not None else ()

    predicate_accuracy = _aligned_accuracy(
        [lit.atom.predicate for lit in expected_literals],
        [lit.atom.predicate for lit in predicted_literals],
    )
    truth_value_accuracy = _aligned_accuracy(
        [str(lit.value) for lit in expected_literals],
        [str(lit.value) for lit in predicted_literals],
    )
    role_f1 = _role_f1(
        [lit.atom for lit in expected_literals],
        [lit.atom for lit in predicted_literals],
    )

    return AstSlotScores(
        parse_ok=parse_ok,
        valid_ok=valid_ok,
        # 評価専用の意味キーで比べる。`content_key()` は ast-family の
        # 算出に使われているので触らない（保存済み family が動く）が、
        # 評価には使えない。命題の順序・AND 条件の順序・priority の
        # 規則 ID に依存しており、どれも書き方であって論理ではない。
        content_match=(
            predicted is not None
            and semantic_key(expected) == semantic_key(predicted)
        ),
        predicate_accuracy=predicate_accuracy,
        role_f1=role_f1,
        truth_value_accuracy=truth_value_accuracy,
        expected_literals=len(expected_literals),
        predicted_literals=len(predicted_literals),
        error=error,
    )


def _empty_scores(error: str) -> AstSlotScores:
    return AstSlotScores(
        parse_ok=False,
        valid_ok=False,
        content_match=False,
        predicate_accuracy=0.0,
        role_f1=0.0,
        truth_value_accuracy=0.0,
        expected_literals=0,
        predicted_literals=0,
        error=error,
    )


def _flatten_literals(doc: AstDocument | None) -> tuple[AstLiteral, ...]:
    if doc is None:
        return ()
    items: list[AstLiteral] = []
    items.extend(f.literal for f in doc.facts)
    for rule in doc.rules:
        items.extend(rule.conditions)
        items.append(rule.conclusion)
    items.extend(AstLiteral(q.atom, _QUERY_VALUE) for q in doc.queries)
    items.extend(
        AstLiteral(q.atom, q.expected)
        for q in doc.quantified_queries
    )
    items.extend(f.literal for f in doc.focuses)
    items.extend(AstLiteral(c.atom, _QUERY_VALUE) for c in doc.closed_worlds)
    return tuple(items)


class _QueryValue:
    def __str__(self) -> str:
        return "?"


_QUERY_VALUE = _QueryValue()  # type: ignore[assignment]


def _aligned_accuracy(expected: list[str], predicted: list[str]) -> float:
    if not expected:
        return 1.0 if not predicted else 0.0
    correct = 0
    for i, value in enumerate(expected):
        if i < len(predicted) and predicted[i] == value:
            correct += 1
    return correct / len(expected)


def _role_f1(expected_atoms: Iterable[AstAtom], predicted_atoms: Iterable[AstAtom]) -> float:
    expected = _role_items(tuple(expected_atoms))
    predicted = _role_items(tuple(predicted_atoms))
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0
    intersection = expected & predicted
    precision = len(intersection) / len(predicted)
    recall = len(intersection) / len(expected)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _role_items(atoms: tuple[AstAtom, ...]) -> set[tuple[int, str, str]]:
    items: set[tuple[int, str, str]] = set()
    for index, atom in enumerate(atoms):
        for role, value in atom.roles:
            items.add((index, role, value))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate KOTOWAKE v2 JIR predictions")
    parser.add_argument("--data", required=True, help="v2 JSONL data path")
    parser.add_argument("--predictions", help="JSONL with id and predicted_jir")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--show", type=int, default=5)
    parser.add_argument("--fail-under-content", type=float, default=None)
    parser.add_argument("--fail-under-role-f1", type=float, default=None)
    args = parser.parse_args(argv)

    examples = load_jsonl(args.data)
    predictions = load_predictions(args.predictions) if args.predictions else None
    summary, items = evaluate_examples(examples, predictions)

    if args.format == "json":
        print(
            json.dumps(
                {
                    "summary": summary.to_dict(),
                    "items": [item.to_dict() for item in items],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(summary.render())
        shown = 0
        for item in items:
            if item.scores.content_match:
                continue
            if shown >= args.show:
                break
            shown += 1
            print()
            print(f"--- {item.example_id} ---")
            print(f"INPUT: {item.input}")
            print(f"SCORES: {item.scores.to_dict()}")

    content_rate = summary.content_match / max(summary.total, 1)
    if args.fail_under_content is not None and content_rate < args.fail_under_content:
        return 1
    if args.fail_under_role_f1 is not None and summary.role_f1 < args.fail_under_role_f1:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
