"""Explicit natural-surface to JIR contract probe (P4-111H).

The probe is authored as data, not generated from the controlled corpus.  Each
case carries an independently written expected JIR and logic result.  The
runner gives the converter only ``input`` and reports parse/content/logic
results separately.  It is a compatibility diagnostic, not training data and
not a replacement for a held-out benchmark.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ...evaluation.logic_result import compare_logic_results
from ...evaluation.v2 import evaluate_jir_prediction
from ...nlp.converter import ConversionResult, natural_to_jir_result
from ...evaluation.semantic_key import semantic_key_of_jir
from ..corpus.gates import run_mechanical_checks
from ..pipeline import run_jir_pipeline


SURFACE_PROBE_VERSION = "kotowake-surface-probe.v1"


class SurfaceProbeContractError(ValueError):
    """Raised when a probe contract is malformed or not independently checkable."""


@dataclass(frozen=True)
class SurfaceProbeCase:
    case_id: str
    family_id: str
    variant: int
    input: str
    expected_jir: str
    expected_logic_result: Mapping[str, Any]


@dataclass(frozen=True)
class SurfaceProbeRun:
    items: tuple[dict[str, Any], ...]

    @property
    def summary(self) -> dict[str, Any]:
        items = self.items
        applicable = sum(bool(item["logic_result_applicable"]) for item in items)
        matched = sum(bool(item["logic_result_match"]) for item in items)
        return {
            "total": len(items),
            "parse_ok": sum(bool(item["parse_ok"]) for item in items),
            "valid_ok": sum(bool(item["valid_ok"]) for item in items),
            "content_match": sum(bool(item["content_match"]) for item in items),
            "logic_result_matched": matched,
            "logic_result_applicable": applicable,
            "logic_result_accuracy": matched / applicable if applicable else 0.0,
            "grounded": sum(bool(item["grounded"]) for item in items),
            "predicted_questions": sum(int(item["predicted_questions"]) for item in items),
            "conversion_errors": sum(bool(item["conversion_error"]) for item in items),
            "pipeline_errors": sum(bool(item["pipeline_error"]) for item in items),
        }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SurfaceProbeContractError(message)


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - parser text varies
        raise SurfaceProbeContractError(f"invalid surface probe JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise SurfaceProbeContractError("surface probe root must be an object")
    return value


def _case_from_json(obj: Mapping[str, Any]) -> SurfaceProbeCase:
    required = ("case_id", "family_id", "variant", "input", "expected_jir", "expected_logic_result")
    missing = [name for name in required if name not in obj]
    _require(not missing, f"surface probe case missing fields: {missing}")
    case = SurfaceProbeCase(
        case_id=str(obj["case_id"]),
        family_id=str(obj["family_id"]),
        variant=int(obj["variant"]),
        input=str(obj["input"]),
        expected_jir=str(obj["expected_jir"]),
        expected_logic_result=dict(obj["expected_logic_result"]),
    )
    _require(case.case_id != "", "surface probe case_id must not be empty")
    _require(case.family_id != "", f"{case.case_id}: family_id must not be empty")
    _require(case.variant >= 0, f"{case.case_id}: variant must be non-negative")
    _require(case.input.strip() != "", f"{case.case_id}: input must not be empty")
    _require("\n" not in case.input and "\r" not in case.input, f"{case.case_id}: input contains a newline")
    _require(case.expected_jir.strip() != "", f"{case.case_id}: expected_jir must not be empty")
    _require(isinstance(obj["expected_logic_result"], dict), f"{case.case_id}: expected logic result must be an object")
    return case


def load_surface_probe(path: str | Path) -> tuple[SurfaceProbeCase, ...]:
    """Load an explicit probe and reject schema/identity shortcuts."""

    payload = _read_json(path)
    _require(payload.get("schema_version") == SURFACE_PROBE_VERSION, "surface probe schema version mismatch")
    _require(
        payload.get("review_status") == "mechanical_contract_only",
        "surface probe must declare mechanical-only review status",
    )
    _require(
        payload.get("review_method") == "explicit_expected_jir_plus_independent_mechanical_checks",
        "surface probe review method is not pinned",
    )
    raw_cases = payload.get("cases")
    _require(isinstance(raw_cases, list) and raw_cases, "surface probe cases must be a non-empty list")
    cases = tuple(_case_from_json(item) for item in raw_cases)
    ids = [case.case_id for case in cases]
    _require(len(ids) == len(set(ids)), "surface probe case IDs must be unique")
    return cases


def audit_surface_probe(cases: Iterable[SurfaceProbeCase]) -> dict[str, Any]:
    """Check the data contract independently of the converter output."""

    cases = tuple(cases)
    issues: list[dict[str, str]] = []
    family_variants: dict[str, dict[int, SurfaceProbeCase]] = defaultdict(dict)
    family_keys: dict[str, set[tuple]] = defaultdict(set)

    for case in cases:
        family_variants[case.family_id][case.variant] = case
        try:
            expected_pipeline = run_jir_pipeline(case.expected_jir)
            expected_logic = expected_pipeline.logic_result.to_jsonable()
            logic_check = compare_logic_results(expected_logic, case.expected_logic_result)
            if not expected_pipeline.parse_ok or not expected_pipeline.valid_ok:
                issues.append({"case_id": case.case_id, "kind": "expected_jir_invalid"})
            if not logic_check.match:
                issues.append({"case_id": case.case_id, "kind": "expected_logic_mismatch"})
            family_keys[case.family_id].add(semantic_key_of_jir(case.expected_jir))
        except Exception as exc:
            issues.append({"case_id": case.case_id, "kind": f"expected_parse_error:{exc}"})

        # Use the gate's independent speech-act/traceability checks, but do
        # not compare negation, modality, numbers, or ASCII tokens against a
        # fabricated source sentence.  Those preservation checks belong to a
        # paraphrase pair, whereas this probe has one authored input.
        checks = run_mechanical_checks("原文", case.input, case.expected_jir)
        contract_failures = []
        if not checks.single_line:
            contract_failures.append("contains_newline")
        if not checks.non_empty:
            contract_failures.append("empty")
        if not checks.gold_arguments_traceable:
            contract_failures.append("gold_arguments_not_traceable")
        if not checks.speech_acts_preserved:
            contract_failures.append("speech_acts_not_preserved")
        if contract_failures:
            issues.append(
                {
                    "case_id": case.case_id,
                    "kind": "surface_contract_failed",
                    "details": ";".join(contract_failures),
                }
            )

    for family_id, variants in sorted(family_variants.items()):
        if len(family_keys[family_id]) != 1:
            issues.append({"family_id": family_id, "kind": "variants_have_different_expected_meanings"})

    return {
        "probe_version": SURFACE_PROBE_VERSION,
        "case_count": len(cases),
        "family_count": len(family_variants),
        "families": {
            family_id: {
                "variants": sorted(variants),
                "case_count": len(variants),
                "semantic_key_count": len(family_keys[family_id]),
            }
            for family_id, variants in sorted(family_variants.items())
        },
        "issues": issues,
        "ok": not issues,
    }


def _conversion_jir(value: Any) -> str:
    if isinstance(value, ConversionResult):
        return value.jir
    if isinstance(value, str):
        return value
    return str(getattr(value, "jir", "") or "")


def run_surface_probe(
    cases: Iterable[SurfaceProbeCase],
    *,
    converter: Callable[[str], Any] = natural_to_jir_result,
) -> SurfaceProbeRun:
    """Run the converter using only each case's natural input."""

    items: list[dict[str, Any]] = []
    for case in cases:
        converted_jir = ""
        conversion_error = ""
        pipeline_error = ""
        holes = 0
        try:
            converted = converter(case.input)
            converted_jir = _conversion_jir(converted)
            holes = len(getattr(converted, "holes", ()) or ())
        except Exception as exc:
            conversion_error = str(exc)

        parse_ok = valid_ok = grounded = False
        content_match = False
        logic_match = False
        logic_applicable = False
        predicted_questions = 0
        predicted_logic: Mapping[str, Any] = {}
        error = ""
        if converted_jir:
            scores = evaluate_jir_prediction(case.expected_jir, converted_jir)
            parse_ok = scores.parse_ok
            valid_ok = scores.valid_ok
            content_match = scores.content_match
            error = scores.error
            try:
                pipeline = run_jir_pipeline(converted_jir)
                predicted_logic = pipeline.logic_result.to_jsonable()
                grounded = pipeline.grounded
                predicted_questions = len(predicted_logic.get("queries", ()))
                comparison = compare_logic_results(case.expected_logic_result, predicted_logic)
                logic_applicable = comparison.applicable
                logic_match = comparison.match
            except Exception as exc:
                pipeline_error = str(exc)
        items.append(
            {
                "case_id": case.case_id,
                "family_id": case.family_id,
                "variant": case.variant,
                "parse_ok": parse_ok,
                "valid_ok": valid_ok,
                "content_match": content_match,
                "logic_result_match": logic_match,
                "logic_result_applicable": logic_applicable,
                "predicted_questions": predicted_questions,
                "grounded": grounded,
                "holes": holes,
                "conversion_error": conversion_error,
                "pipeline_error": pipeline_error,
                "error": error,
                "predicted_jir": converted_jir,
                "predicted_logic_result": predicted_logic,
            }
        )
    return SurfaceProbeRun(tuple(items))


__all__ = [
    "SURFACE_PROBE_VERSION",
    "SurfaceProbeCase",
    "SurfaceProbeContractError",
    "SurfaceProbeRun",
    "audit_surface_probe",
    "load_surface_probe",
    "run_surface_probe",
    "sha256_file",
]
