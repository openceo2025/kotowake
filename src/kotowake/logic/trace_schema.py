"""Serializable proof trace records for v2 datasets and evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .trace import (
    ConflictResolution,
    FactAssertion,
    InquiryOrdering,
    RuleFiring,
    SolverEvaluation,
    TraceStep,
)


@dataclass(frozen=True)
class TraceRecord:
    kind: str
    atom: str
    value: str
    message: str
    source_id: str = ""
    source_kind: str = ""
    used: tuple[tuple[str, str], ...] = ()
    winners: tuple[str, ...] = ()
    losers: tuple[str, ...] = ()
    reason: str = ""
    solver: str = ""
    competing: tuple[tuple[str, str, str], ...] = ()
    tension: int = 0  # 結論に現れない反対証拠の量（CLAUDE.md §4 / roadmap-v3 §1）

    def to_jsonable(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "kind": self.kind,
            "atom": self.atom,
            "value": self.value,
            "message": self.message,
            "source_id": self.source_id,
            "source_kind": self.source_kind,
            "used": [list(item) for item in self.used],
            "winners": list(self.winners),
            "losers": list(self.losers),
            "reason": self.reason,
            "solver": self.solver,
            "competing": [list(item) for item in self.competing],
        }
        # 緊張が無いときはキー自体を出さない。既存 golden の trace JSON と
        # バイト一致を保つため（G0 は表現の追加であって出力の変更ではない）。
        if self.tension:
            record["tension"] = self.tension
        return record

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "TraceRecord":
        return cls(
            kind=str(obj["kind"]),
            atom=str(obj["atom"]),
            value=str(obj.get("value", "")),
            message=str(obj.get("message", "")),
            source_id=str(obj.get("source_id", "")),
            source_kind=str(obj.get("source_kind", "")),
            used=tuple((str(a), str(v)) for a, v in obj.get("used", [])),
            winners=tuple(str(x) for x in obj.get("winners", [])),
            losers=tuple(str(x) for x in obj.get("losers", [])),
            reason=str(obj.get("reason", "")),
            solver=str(obj.get("solver", "")),
            competing=tuple(
                (str(source_id), str(source_kind), str(value))
                for source_id, source_kind, value in obj.get("competing", [])
            ),
            tension=int(obj.get("tension", 0)),
        )


def trace_to_records(trace: Sequence[TraceStep]) -> tuple[TraceRecord, ...]:
    return tuple(_step_to_record(step) for step in trace)


def _step_to_record(step: TraceStep) -> TraceRecord:
    if isinstance(step, FactAssertion):
        return TraceRecord(
            kind="fact_assertion",
            atom=str(step.atom),
            value=str(step.value),
            message=step.describe(),
            source_id=step.fact_id,
            source_kind="事実",
        )
    if isinstance(step, RuleFiring):
        return TraceRecord(
            kind="rule_firing",
            atom=str(step.atom),
            value=str(step.value),
            message=step.describe(),
            source_id=step.rule_id,
            source_kind=step.kind,
            used=tuple((str(atom), str(value)) for atom, value in step.used),
        )
    if isinstance(step, ConflictResolution):
        return TraceRecord(
            kind="conflict_resolution",
            atom=str(step.atom),
            value=str(step.value),
            message=step.describe(),
            winners=step.winners,
            losers=step.losers,
            reason=step.reason,
            competing=tuple(
                (source_id, source_kind, str(value))
                for source_id, source_kind, value in step.competing
            ),
            tension=step.tension,
        )
    if isinstance(step, InquiryOrdering):
        return TraceRecord(
            kind="inquiry_ordering",
            atom=str(step.atom),
            value="",
            message=step.describe(),
            # 順位と理由を used に載せる（(前提, 理由) の対をそのまま保つ）
            used=step.ordered,
            reason=f"dimension={step.dimension}",
        )
    if isinstance(step, SolverEvaluation):
        return TraceRecord(
            kind="solver_evaluation",
            atom=str(step.atom),
            value=str(step.value),
            message=step.describe(),
            source_kind="制約",
            used=step.inputs,
            reason=step.reason,
            solver=step.solver,
        )
    return TraceRecord(
        kind=type(step).__name__,
        atom=str(step.atom),
        value="",
        message=step.describe(),
    )


def trace_records_to_jsonable(records: Sequence[TraceRecord]) -> list[dict[str, Any]]:
    return [record.to_jsonable() for record in records]


def trace_records_from_jsonable(items: Sequence[dict[str, Any]]) -> tuple[TraceRecord, ...]:
    return tuple(TraceRecord.from_jsonable(dict(item)) for item in items)
