"""One-shot rule-only baseline for the controlled maintenance corpus.

This module deliberately keeps the baseline small and auditable.  It verifies
the generated corpus and its held-out assignment before converting any input,
then sends only the natural-language input through the production rule bridge.
Gold JIR, formulas, labels, and traces never enter the conversion call.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ...nlp.converter import ConversionResult, natural_to_jir_result
from ...v2.pipeline import run_jir_pipeline
from .adapter import JFLDExample, load_adapted_jsonl
from .controlled import (
    CONTROLLED_CONFIG_DEPTHS,
    CONTROLLED_DATASET,
    CONTROLLED_LABELS,
    CONTROLLED_REVISION,
)
from .controlled_review import SurfaceReviewPolicy, review_controlled_surface
from .scorer import FJLDScoreReport, score_common
from .split import assign_jfld_splits


BASELINE_VERSION = "controlled-rule-only-baseline.v1"
CONTROLLED_SCHEMA_VERSION = "kotowake-controlled-maintenance.v1"
EXPECTED_SURFACE_VARIANTS = 4
DEV_EVAL_SIZE = 144
# P4-111G is a one-shot measurement against the reviewed surface4 artifact.
# A new generated corpus requires a new baseline version and new seals; it must
# not silently replace this input under the same command.
CONTROLLED_SOURCE_SHA256 = "8ac24cae6ad03b792e62e5c48850252d5ba5027776d98c8f87586f6cb46af652"
CONTROLLED_GENERATION_REPORT_SHA256 = "3505f2afc8e1651a390eaeb060d0ac8b51468cf7b424b053da74f845fa30c406"
CONTROLLED_REVIEW_REPORT_SHA256 = "64c45a40c84549fff0fd95bcaa005d718dffe128ffcc12c1753fcce4449126d8"
_VARIANT_RE = re.compile(r"設備\d+-(?:D1_minus|D1|D3|D8)-(?P<variant>\d+)")


class BaselineContractError(ValueError):
    """Raised when a controlled-baseline input is not authenticated."""


@dataclass(frozen=True)
class VerifiedControlledEval:
    """The only rows that a controlled baseline is allowed to score."""

    examples: tuple[JFLDExample, ...]
    source_sha256: str
    dev_eval_ids_sha256: str
    generation_report_sha256: str
    review_report_sha256: str


@dataclass(frozen=True)
class BaselineRun:
    """Predictions and diagnostics produced by the rule-only bridge."""

    predictions: dict[str, dict[str, Any]]
    conversion_failures: tuple[dict[str, str], ...]
    pipeline_failures: tuple[dict[str, str], ...]
    hole_counts: dict[str, int]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id_digest(ids: Iterable[str]) -> str:
    payload = "\n".join(sorted(str(value) for value in ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - exact parser errors vary
        raise BaselineContractError(f"invalid JSON artifact: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise BaselineContractError(f"JSON artifact is not an object: {path}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BaselineContractError(message)


def _verify_generation_report(
    report: Mapping[str, Any],
    examples: tuple[JFLDExample, ...],
) -> dict[str, str]:
    _require(
        report.get("schema_version") == CONTROLLED_SCHEMA_VERSION,
        "controlled generation schema version is not pinned",
    )
    _require(report.get("dataset") == CONTROLLED_DATASET, "controlled dataset mismatch")
    _require(report.get("revision") == CONTROLLED_REVISION, "controlled revision mismatch")
    _require(report.get("gate", {}).get("status") == "pass", "controlled generation gate is not pass")
    _require(report.get("gate", {}).get("overlap_ok") is True, "controlled overlap gate is not pass")
    _require(report.get("gate", {}).get("balance_ok") is True, "controlled balance gate is not pass")

    spec = report.get("spec", {})
    _require(spec.get("surface_variants") == EXPECTED_SURFACE_VARIANTS, "surface variant contract mismatch")
    _require(spec.get("configs") == CONTROLLED_CONFIG_DEPTHS, "controlled config contract mismatch")
    _require(tuple(spec.get("labels", ())) == CONTROLLED_LABELS, "controlled label contract mismatch")

    counts = report.get("counts", {})
    _require(counts.get("all") == len(examples), "generation count does not match adapted data")
    _require(
        counts.get("by_split") == {"dev_eval": DEV_EVAL_SIZE, "dev_tune": DEV_EVAL_SIZE, "train": 672},
        "controlled split counts are not the sealed 4-variant counts",
    )

    assignment = assign_jfld_splits(examples)
    recorded = report.get("assignment", {}).get("by_example")
    _require(isinstance(recorded, dict), "generation report has no example assignment")
    expected = dict(sorted(assignment.by_example.items()))
    _require(dict(sorted(recorded.items())) == expected, "generation assignment does not match adapted data")
    _require(
        sum(split == "dev_eval" for split in assignment.by_example.values()) == DEV_EVAL_SIZE,
        "controlled dev_eval size is not 144",
    )
    return expected


def load_verified_controlled_eval(
    gold_path: str | Path,
    generation_report_path: str | Path,
    review_report_path: str | Path,
) -> VerifiedControlledEval:
    """Verify the controlled artifacts and return only the held-out rows."""

    gold_path = Path(gold_path)
    generation_report_path = Path(generation_report_path)
    review_report_path = Path(review_report_path)
    for path in (gold_path, generation_report_path, review_report_path):
        _require(path.is_file(), f"required controlled artifact is missing: {path}")

    actual_hashes = {
        "gold": sha256_file(gold_path),
        "generation": sha256_file(generation_report_path),
        "review": sha256_file(review_report_path),
    }
    _require(actual_hashes["gold"] == CONTROLLED_SOURCE_SHA256, "controlled gold SHA-256 is not the P4-111G seal")
    _require(
        actual_hashes["generation"] == CONTROLLED_GENERATION_REPORT_SHA256,
        "controlled generation report SHA-256 is not the P4-111G seal",
    )
    _require(
        actual_hashes["review"] == CONTROLLED_REVIEW_REPORT_SHA256,
        "controlled review report SHA-256 is not the P4-111G seal",
    )

    examples = tuple(load_adapted_jsonl(str(gold_path)))
    _require(bool(examples), "controlled adapted corpus is empty")
    ids = [example.example_id for example in examples]
    _require(len(ids) == len(set(ids)), "controlled adapted corpus contains duplicate IDs")
    for example in examples:
        _require(example.dataset == CONTROLLED_DATASET, f"dataset mismatch for {example.example_id}")
        _require(example.dataset_revision == CONTROLLED_REVISION, f"revision mismatch for {example.example_id}")
        _require(example.source_split == "controlled", f"unexpected source split for {example.example_id}")
        _require(example.config in CONTROLLED_CONFIG_DEPTHS, f"unknown config for {example.example_id}")
        _require(example.label in CONTROLLED_LABELS, f"unknown label for {example.example_id}")

    generation_report = _read_json(generation_report_path)
    assignment = _verify_generation_report(generation_report, examples)

    review_report = _read_json(review_report_path)
    review = review_report.get("review")
    _require(isinstance(review, dict), "surface review report is missing review data")
    _require(review.get("ok") is True, "controlled surface review is not pass")
    _require(review.get("example_count") == len(examples), "surface review count mismatch")
    _require(
        tuple(review.get("policy", {}).get("expected_variants", ()))
        == tuple(range(EXPECTED_SURFACE_VARIANTS)),
        "surface review variant policy mismatch",
    )
    independent_review = review_controlled_surface(
        examples,
        policy=SurfaceReviewPolicy(expected_variants=tuple(range(EXPECTED_SURFACE_VARIANTS))),
    )
    _require(independent_review.get("ok") is True, "independent surface review is not pass")
    # JSON object keys are strings on disk while the in-memory reviewer keeps
    # integer variant keys.  Compare their JSON-normalized representations so
    # this check authenticates content rather than Python key types.
    normalized_independent = json.loads(
        json.dumps(independent_review, ensure_ascii=False, sort_keys=True)
    )
    _require(
        normalized_independent == review,
        "stored surface review differs from recomputed review",
    )

    selected = tuple(
        sorted(
            (example for example in examples if assignment[example.example_id] == "dev_eval"),
            key=lambda example: example.example_id,
        )
    )
    _require(len(selected) == DEV_EVAL_SIZE, "selected controlled dev_eval is not 144 rows")
    return VerifiedControlledEval(
        examples=selected,
        source_sha256=sha256_file(gold_path),
        dev_eval_ids_sha256=stable_id_digest(example.example_id for example in selected),
        generation_report_sha256=sha256_file(generation_report_path),
        review_report_sha256=sha256_file(review_report_path),
    )


def _conversion_jir(value: Any) -> str:
    if isinstance(value, ConversionResult):
        return value.jir
    if isinstance(value, str):
        return value
    return str(getattr(value, "jir", "") or "")


def build_rule_only_predictions(
    examples: Iterable[JFLDExample],
    *,
    converter: Callable[[str], Any] = natural_to_jir_result,
) -> BaselineRun:
    """Convert input text only, then execute each produced JIR."""

    predictions: dict[str, dict[str, Any]] = {}
    conversion_failures: list[dict[str, str]] = []
    pipeline_failures: list[dict[str, str]] = []
    hole_counts: Counter[str] = Counter()

    for example in examples:
        prediction: dict[str, Any] = {"id": example.example_id, "jir": ""}
        try:
            converted = converter(example.input)
            jir = _conversion_jir(converted)
            prediction["jir"] = jir
            holes = getattr(converted, "holes", ()) or ()
            prediction["hole_count"] = len(holes)
            hole_counts[example.config] += len(holes)
        except Exception as exc:
            conversion_failures.append({"id": example.example_id, "error": str(exc)})
            prediction["conversion_error"] = str(exc)
            predictions[example.example_id] = prediction
            continue

        if not prediction["jir"]:
            conversion_failures.append({"id": example.example_id, "error": "empty JIR"})
            predictions[example.example_id] = prediction
            continue

        try:
            pipeline = run_jir_pipeline(prediction["jir"])
            prediction["logic_result"] = pipeline.logic_result.to_jsonable()
            prediction["trace"] = [record.to_jsonable() for record in pipeline.trace]
            prediction["answer"] = pipeline.answer
            prediction["parse_ok"] = pipeline.parse_ok
            prediction["valid_ok"] = pipeline.valid_ok
            prediction["grounded"] = pipeline.grounded
        except Exception as exc:
            pipeline_failures.append({"id": example.example_id, "error": str(exc)})
            prediction["pipeline_error"] = str(exc)
        predictions[example.example_id] = prediction

    return BaselineRun(
        predictions=predictions,
        conversion_failures=tuple(conversion_failures),
        pipeline_failures=tuple(pipeline_failures),
        hole_counts=dict(sorted(hole_counts.items())),
    )


def score_rule_only(
    verified: VerifiedControlledEval,
    run: BaselineRun,
) -> FJLDScoreReport:
    """Score only the verified held-out examples with the shared scorer."""

    expected_ids = {example.example_id for example in verified.examples}
    _require(set(run.predictions) == expected_ids, "prediction IDs do not match controlled dev_eval")
    return score_common(verified.examples, run.predictions)


def grouped_summary(
    verified: VerifiedControlledEval,
    predictions: Mapping[str, Any],
    *,
    field: str,
) -> dict[str, dict[str, Any]]:
    """Render the shared score summary by config, label, or surface variant."""

    groups: dict[str, list[JFLDExample]] = {}
    for example in verified.examples:
        if field == "config":
            key = example.config
        elif field == "label":
            key = example.label
        elif field == "variant":
            match = _VARIANT_RE.search(example.input)
            _require(match is not None, f"controlled variant token missing: {example.example_id}")
            key = match.group("variant")
        else:  # pragma: no cover - internal API guard
            raise ValueError(f"unsupported grouping field: {field}")
        groups.setdefault(key, []).append(example)
    return {
        key: score_common(rows, predictions).summary.to_jsonable()
        for key, rows in sorted(groups.items())
    }


__all__ = [
    "BASELINE_VERSION",
    "CONTROLLED_GENERATION_REPORT_SHA256",
    "CONTROLLED_REVIEW_REPORT_SHA256",
    "CONTROLLED_SOURCE_SHA256",
    "BaselineContractError",
    "BaselineRun",
    "DEV_EVAL_SIZE",
    "EXPECTED_SURFACE_VARIANTS",
    "VerifiedControlledEval",
    "build_rule_only_predictions",
    "grouped_summary",
    "load_verified_controlled_eval",
    "score_rule_only",
    "sha256_file",
    "stable_id_digest",
]
