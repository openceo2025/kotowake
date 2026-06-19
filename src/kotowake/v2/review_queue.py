"""Candidate review queue with accept/reject/rewrite records."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .authoring import AuthoringCase, build_example, load_cases_jsonl
from .dataset import V2Example, dump_jsonl

ACTION_ACCEPT = "accept"
ACTION_REJECT = "reject"
ACTION_REWRITE = "rewrite"
ACTION_PENDING = "pending"


@dataclass(frozen=True)
class ReviewDecision:
    example_id: str
    action: str
    reason: str = ""
    input: str = ""
    target_jir: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "ReviewDecision":
        action = str(obj.get("action", "")).lower()
        if action not in {ACTION_ACCEPT, ACTION_REJECT, ACTION_REWRITE}:
            raise ValueError(f"unknown review action: {action}")
        return cls(
            example_id=str(obj.get("id") or obj["example_id"]),
            action=action,
            reason=str(obj.get("reason", "")),
            input=str(obj.get("input", "")),
            target_jir=str(obj.get("target_jir", obj.get("jir", ""))),
            metadata=dict(obj.get("metadata", {})),
        )


@dataclass(frozen=True)
class ReviewRecord:
    example_id: str
    action: str
    accepted: bool
    gate_ok: bool
    errors: tuple[str, ...] = ()
    reason: str = ""

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "action": self.action,
            "accepted": self.accepted,
            "gate_ok": self.gate_ok,
            "errors": list(self.errors),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ReviewQueueResult:
    accepted_examples: tuple[V2Example, ...]
    records: tuple[ReviewRecord, ...]

    @property
    def pending(self) -> int:
        return sum(record.action == ACTION_PENDING for record in self.records)

    @property
    def rejected(self) -> int:
        return sum(record.action == ACTION_REJECT for record in self.records)

    @property
    def failed(self) -> int:
        return sum(record.action != ACTION_REJECT and not record.gate_ok for record in self.records)

    @property
    def ok(self) -> bool:
        return self.pending == 0 and self.failed == 0

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "total": len(self.records),
            "accepted": len(self.accepted_examples),
            "rejected": self.rejected,
            "pending": self.pending,
            "failed": self.failed,
            "ok": self.ok,
            "records": [record.to_jsonable() for record in self.records],
        }


def apply_review_queue(
    cases: tuple[AuthoringCase, ...],
    decisions: dict[str, ReviewDecision],
    *,
    auto_accept_clean: bool = False,
) -> ReviewQueueResult:
    accepted: list[V2Example] = []
    records: list[ReviewRecord] = []
    for case in cases:
        decision = decisions.get(case.example_id)
        action = decision.action if decision else ACTION_PENDING
        if decision is None and auto_accept_clean:
            action = ACTION_ACCEPT

        if action == ACTION_PENDING:
            records.append(ReviewRecord(case.example_id, ACTION_PENDING, False, False))
            continue
        if action == ACTION_REJECT:
            records.append(
                ReviewRecord(case.example_id, ACTION_REJECT, False, True, reason=decision.reason)
            )
            continue

        reviewed_case = _rewrite_case(case, decision) if action == ACTION_REWRITE else case
        example, report = build_example(reviewed_case)
        if report.ok and example is not None:
            accepted.append(example)
            records.append(
                ReviewRecord(
                    case.example_id,
                    action,
                    True,
                    True,
                    reason=decision.reason if decision else "",
                )
            )
        else:
            records.append(
                ReviewRecord(
                    case.example_id,
                    action,
                    False,
                    False,
                    report.errors,
                    reason=decision.reason if decision else "",
                )
            )
    return ReviewQueueResult(tuple(accepted), tuple(records))


def _rewrite_case(case: AuthoringCase, decision: ReviewDecision | None) -> AuthoringCase:
    if decision is None:
        return case
    return AuthoringCase(
        example_id=case.example_id,
        input=decision.input or case.input,
        target_jir=decision.target_jir or case.target_jir,
        metadata={**case.metadata, **decision.metadata, "review_action": ACTION_REWRITE},
    )


def load_decisions_jsonl(path: str | Path) -> dict[str, ReviewDecision]:
    decisions: dict[str, ReviewDecision] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                decision = ReviewDecision.from_jsonable(json.loads(line))
            except Exception as e:
                raise ValueError(f"{path}:{line_no}: invalid review decision: {e}") from e
            decisions[decision.example_id] = decision
    return decisions


def dump_review_report(result: ReviewQueueResult, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(result.to_jsonable(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply review decisions to v2 candidates")
    parser.add_argument("--candidates", required=True, help="Candidate JSONL")
    parser.add_argument("--decisions", help="Review decision JSONL")
    parser.add_argument("--accepted-output", help="Write accepted v2 examples")
    parser.add_argument("--report-output", help="Write review report JSON")
    parser.add_argument("--auto-accept-clean", action="store_true")
    parser.add_argument("--fail-on-pending", action="store_true")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)

    cases = load_cases_jsonl(args.candidates)
    decisions = load_decisions_jsonl(args.decisions) if args.decisions else {}
    result = apply_review_queue(
        cases,
        decisions,
        auto_accept_clean=args.auto_accept_clean,
    )

    if args.accepted_output:
        dump_jsonl(result.accepted_examples, args.accepted_output)
    if args.report_output:
        dump_review_report(result, args.report_output)

    payload = result.to_jsonable()
    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"total: {payload['total']}")
        print(f"accepted: {payload['accepted']}")
        print(f"rejected: {payload['rejected']}")
        print(f"pending: {payload['pending']}")
        print(f"failed: {payload['failed']}")

    if args.fail_on_pending and not result.ok:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
