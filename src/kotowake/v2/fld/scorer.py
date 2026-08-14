"""Shared scorer for JFLD labels, KOTOWAKE candidates, and renderers."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ...evaluation.logic_result import compare_logic_results
from ...evaluation.v2 import evaluate_jir_prediction
from ...logic.trace_schema import TraceRecord, trace_records_from_jsonable
from ..dataset import LogicResultRecord, V2Example
from ..grounding import check_trace_grounding
from .adapter import JFLDExample, normalize_jfld_label


SCORER_VERSION = "jfld-common-scorer.v1"


@dataclass(frozen=True)
class FJLDPrediction:
    label: str | None = None
    jir: str = ""
    logic_result: LogicResultRecord | Mapping[str, Any] | None = None
    trace: tuple[TraceRecord, ...] = ()
    answer: str = ""


@dataclass(frozen=True)
class FJLDItemScore:
    example_id: str
    gold_label: str
    predicted_label: str
    label_match: bool
    logic_result_match: bool
    logic_result_applicable: bool
    parse_ok: bool
    valid_ok: bool
    content_match: bool
    trace_fidelity: float
    trace_exact_match: bool
    grounded: bool
    unsafe_false_positive: bool
    error: str = ""

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "gold_label": self.gold_label,
            "predicted_label": self.predicted_label,
            "label_match": self.label_match,
            "logic_result_match": self.logic_result_match,
            "logic_result_applicable": self.logic_result_applicable,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "content_match": self.content_match,
            "trace_fidelity": self.trace_fidelity,
            "trace_exact_match": self.trace_exact_match,
            "grounded": self.grounded,
            "unsafe_false_positive": self.unsafe_false_positive,
            "error": self.error,
        }


@dataclass(frozen=True)
class FJLDScoreSummary:
    total: int
    label_correct: int
    logic_result_matched: int
    logic_result_applicable: int
    parse_ok: int
    valid_ok: int
    content_match: int
    trace_exact_match: int
    grounded: int
    trace_fidelity: float
    unsafe_false_positive: int
    unsafe_false_positive_denominator: int

    @property
    def label_accuracy(self) -> float:
        return self.label_correct / self.total if self.total else 0.0

    @property
    def logic_result_accuracy(self) -> float:
        return (
            self.logic_result_matched / self.logic_result_applicable
            if self.logic_result_applicable
            else 0.0
        )

    @property
    def unsafe_false_positive_rate(self) -> float:
        return (
            self.unsafe_false_positive / self.unsafe_false_positive_denominator
            if self.unsafe_false_positive_denominator
            else 0.0
        )

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "label_correct": self.label_correct,
            "label_accuracy": self.label_accuracy,
            "logic_result_matched": self.logic_result_matched,
            "logic_result_applicable": self.logic_result_applicable,
            "logic_result_accuracy": self.logic_result_accuracy,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "content_match": self.content_match,
            "trace_exact_match": self.trace_exact_match,
            "grounded": self.grounded,
            "trace_fidelity": self.trace_fidelity,
            "unsafe_false_positive": self.unsafe_false_positive,
            "unsafe_false_positive_denominator": self.unsafe_false_positive_denominator,
            "unsafe_false_positive_rate": self.unsafe_false_positive_rate,
        }

    def render(self) -> str:
        return "\n".join(
            (
                f"total: {self.total}",
                f"label_accuracy: {self.label_correct}/{self.total} = {self.label_accuracy:.1%}",
                f"logic_result_accuracy: {self.logic_result_matched}/{self.logic_result_applicable} = {self.logic_result_accuracy:.1%}",
                f"parse_ok: {self.parse_ok}/{self.total}",
                f"valid_ok: {self.valid_ok}/{self.total}",
                f"content_match: {self.content_match}/{self.total}",
                f"trace_fidelity: {self.trace_fidelity:.1%}",
                f"trace_exact_match: {self.trace_exact_match}/{self.total}",
                f"grounded: {self.grounded}/{self.total}",
                "unsafe_false_positive: "
                f"{self.unsafe_false_positive}/{self.unsafe_false_positive_denominator}"
                f" = {self.unsafe_false_positive_rate:.1%}",
            )
        )


@dataclass(frozen=True)
class FJLDScoreReport:
    summary: FJLDScoreSummary
    items: tuple[FJLDItemScore, ...]
    scorer_version: str = SCORER_VERSION

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "scorer_version": self.scorer_version,
            "summary": self.summary.to_jsonable(),
            "items": [item.to_jsonable() for item in self.items],
        }

    def render(self, *, show_failures: int = 5) -> str:
        lines = [self.scorer_version, "", self.summary.render()]
        failures = [item for item in self.items if not item.label_match][:show_failures]
        if failures:
            lines.extend(("", "label failures:"))
            lines.extend(
                f"- {item.example_id}: gold={item.gold_label} predicted={item.predicted_label}"
                for item in failures
            )
        return "\n".join(lines)


class CommonScorer:
    """State-free facade used by baselines and model adapters alike."""

    name = SCORER_VERSION

    def score(
        self,
        examples: Iterable[JFLDExample],
        predictions: Mapping[str, Any],
    ) -> FJLDScoreReport:
        return score_common(examples, predictions)


JFLDCommonScorer = CommonScorer


def _as_logic_json(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, LogicResultRecord):
        return value.to_jsonable()
    if hasattr(value, "to_jsonable"):
        return dict(value.to_jsonable())
    return dict(value)


def _as_trace(value: Any) -> tuple[TraceRecord, ...]:
    if value is None:
        return ()
    if isinstance(value, tuple) and all(isinstance(item, TraceRecord) for item in value):
        return value
    if isinstance(value, list) or isinstance(value, tuple):
        if all(isinstance(item, TraceRecord) for item in value):
            return tuple(value)
        return trace_records_from_jsonable(value)
    return ()


def _label_from_logic(result: Mapping[str, Any]) -> str | None:
    queries = result.get("queries", ()) or ()
    if not queries:
        return None
    value = str(dict(queries[0]).get("value", "")).strip()
    mapping = {"真": "PROVED", "偽": "DISPROVED", "不明": "UNKNOWN"}
    return mapping.get(value)


def coerce_prediction(prediction: Any) -> FJLDPrediction:
    """Accept a label, JSON object, V2Example, or scorer prediction object."""

    if prediction is None:
        return FJLDPrediction()
    if isinstance(prediction, FJLDPrediction):
        return prediction
    if isinstance(prediction, JFLDExample):
        return FJLDPrediction(
            label=prediction.label,
            jir=prediction.target_jir,
            logic_result=prediction.gold_logic_result,
            trace=prediction.source_trace,
        )
    if isinstance(prediction, V2Example):
        return FJLDPrediction(
            jir=prediction.target_jir,
            logic_result=prediction.logic_result,
            trace=prediction.trace,
            answer=prediction.answer,
        )
    if isinstance(prediction, str):
        return FJLDPrediction(label=normalize_jfld_label(prediction))
    if isinstance(prediction, Mapping):
        logic = prediction.get("logic_result")
        label_value = (
            prediction.get("label")
            or prediction.get("predicted_label")
            or prediction.get("world_assump_label")
        )
        label = normalize_jfld_label(label_value) if label_value else None
        logic_json = _as_logic_json(logic)
        if label is None:
            label = _label_from_logic(logic_json)
        return FJLDPrediction(
            label=label,
            jir=str(prediction.get("jir", prediction.get("predicted_jir", "")) or ""),
            logic_result=logic_json or None,
            trace=_as_trace(prediction.get("trace")),
            answer=str(prediction.get("answer", "") or ""),
        )
    raise TypeError(f"unsupported prediction type: {type(prediction)!r}")


def _prediction_logic(prediction: FJLDPrediction, example: JFLDExample) -> dict[str, Any]:
    explicit = _as_logic_json(prediction.logic_result)
    if explicit.get("queries"):
        return explicit
    if prediction.label is None:
        return {}
    gold_queries = example.gold_logic_result.to_jsonable().get("queries", [])
    if not gold_queries:
        return {}
    query = dict(gold_queries[0])
    query["value"] = {"PROVED": "真", "DISPROVED": "偽", "UNKNOWN": "不明"}[prediction.label]
    return {"queries": [query]}


def _trace_signature(record: TraceRecord) -> tuple[Any, ...]:
    return (
        record.kind,
        record.atom,
        record.value,
        record.source_kind,
        tuple(sorted(record.used)),
        tuple(record.winners),
        tuple(record.losers),
        record.reason,
    )


def _trace_fidelity(
    gold: Sequence[TraceRecord], predicted: Sequence[TraceRecord]
) -> tuple[float, bool]:
    gold_counter = Counter(_trace_signature(record) for record in gold)
    predicted_counter = Counter(_trace_signature(record) for record in predicted)
    matched = sum((gold_counter & predicted_counter).values())
    if not gold_counter and not predicted_counter:
        return 1.0, True
    if not gold_counter or not predicted_counter:
        return 0.0, False
    precision = matched / sum(predicted_counter.values())
    recall = matched / sum(gold_counter.values())
    fidelity = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return fidelity, gold_counter == predicted_counter


def score_prediction(example: JFLDExample, prediction: Any) -> FJLDItemScore:
    pred = coerce_prediction(prediction)
    predicted_logic = _prediction_logic(pred, example)
    gold_logic = example.gold_logic_result.to_jsonable()
    logic_comparison = compare_logic_results(gold_logic, predicted_logic)

    parse_ok = valid_ok = content_match = False
    errors: list[str] = list(example.conversion_issues)
    if pred.jir:
        jir_scores = evaluate_jir_prediction(example.target_jir, pred.jir)
        parse_ok = jir_scores.parse_ok
        valid_ok = jir_scores.valid_ok
        content_match = jir_scores.content_match
        if jir_scores.error:
            errors.append(jir_scores.error)

    trace_fidelity, trace_exact = _trace_fidelity(example.source_trace, pred.trace)
    predicted_label = pred.label or _label_from_logic(predicted_logic) or "MISSING"
    label_match = predicted_label == example.label
    unsafe = example.label != "PROVED" and predicted_label == "PROVED"
    # A label-only baseline is intentionally not trace-grounded: it may get
    # the answer right, but it has not supplied an auditable proof path.  For
    # full outputs, use the existing strict renderer contract rather than a
    # presence-only heuristic.
    grounded = False
    if pred.answer and pred.jir and pred.trace:
        grounded = check_trace_grounding(
            pred.answer,
            LogicResultRecord.from_jsonable(predicted_logic),
            tuple(pred.trace),
        ).grounded
    return FJLDItemScore(
        example_id=example.example_id,
        gold_label=example.label,
        predicted_label=predicted_label,
        label_match=label_match,
        logic_result_match=logic_comparison.match,
        logic_result_applicable=logic_comparison.applicable,
        parse_ok=parse_ok,
        valid_ok=valid_ok,
        content_match=content_match,
        trace_fidelity=trace_fidelity,
        trace_exact_match=trace_exact,
        grounded=grounded,
        unsafe_false_positive=unsafe,
        error="; ".join(errors),
    )


def score_common(
    examples: Iterable[JFLDExample],
    predictions: Mapping[str, Any],
) -> FJLDScoreReport:
    items = tuple(
        score_prediction(example, predictions.get(example.example_id))
        for example in examples
    )
    unsafe_denominator = sum(item.gold_label != "PROVED" for item in items)
    summary = FJLDScoreSummary(
        total=len(items),
        label_correct=sum(item.label_match for item in items),
        logic_result_matched=sum(item.logic_result_match for item in items),
        logic_result_applicable=sum(item.logic_result_applicable for item in items),
        parse_ok=sum(item.parse_ok for item in items),
        valid_ok=sum(item.valid_ok for item in items),
        content_match=sum(item.content_match for item in items),
        trace_exact_match=sum(item.trace_exact_match for item in items),
        grounded=sum(item.grounded for item in items),
        trace_fidelity=(sum(item.trace_fidelity for item in items) / len(items) if items else 0.0),
        unsafe_false_positive=sum(item.unsafe_false_positive for item in items),
        unsafe_false_positive_denominator=unsafe_denominator,
    )
    return FJLDScoreReport(summary, items)


def load_prediction_jsonl(path: str | Path) -> dict[str, Any]:
    predictions: dict[str, Any] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            example_id = str(obj.get("id", obj.get("example_id", "")))
            if not example_id:
                raise ValueError(f"{path}:{line_no}: prediction row has no id")
            predictions[example_id] = obj
    return predictions


__all__ = [
    "FJLDItemScore",
    "FJLDPrediction",
    "FJLDScoreReport",
    "FJLDScoreSummary",
    "CommonScorer",
    "JFLDCommonScorer",
    "SCORER_VERSION",
    "coerce_prediction",
    "load_prediction_jsonl",
    "score_common",
    "score_prediction",
]
