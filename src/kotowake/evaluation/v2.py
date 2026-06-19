"""v2 evaluation metrics.

These metrics intentionally avoid raw token loss.  They compare canonical AST
content and individual logical slots so progress is visible before full exact
logical equivalence is achieved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..jir.ast import AstAtom, AstDocument, AstLiteral
from ..jir.parser import JirParseError
from ..jir.validator import ERROR, validate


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


def _parse_doc_for_validation(text: str):
    from ..jir.parser import parse_document

    return parse_document(text)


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
        content_match=(
            predicted is not None
            and expected.content_key(ignore_ids=True)
            == predicted.content_key(ignore_ids=True)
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
