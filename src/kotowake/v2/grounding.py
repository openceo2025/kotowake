"""Trace-grounding checks for deterministic v2 answers."""

from __future__ import annotations

from dataclasses import dataclass

from ..logic.trace_schema import TraceRecord
from .dataset import LogicResultRecord


@dataclass(frozen=True)
class GroundingReport:
    grounded: bool
    errors: tuple[str, ...] = ()


def check_trace_grounding(
    answer: str,
    logic_result: LogicResultRecord,
    trace: tuple[TraceRecord, ...],
) -> GroundingReport:
    """Check the deterministic renderer contract.

    This is intentionally strict for the v2 thin slice: the answer must mention
    every query result and include every trace message it claims as a basis.
    Neural verbalizers can later use a softer verifier, but the deterministic
    renderer should satisfy this exact contract.
    """

    errors: list[str] = []

    for query in logic_result.queries:
        atom = query.get("atom", "")
        value = query.get("value", "")
        if atom and atom not in answer:
            errors.append(f"missing query atom in answer: {atom}")
        if value and value != "不明" and value not in answer:
            errors.append(f"missing query value in answer: {value}")
        if value == "不明" and "未確定" not in answer and "不明" not in answer:
            errors.append("unknown query result is not marked as unknown")

    for record in trace:
        if record.message and record.message not in answer:
            errors.append(f"missing trace message in answer: {record.message}")

    return GroundingReport(not errors, tuple(errors))
