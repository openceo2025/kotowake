"""Versioned, non-destructive corpus tier rebuilding.

Historical candidate files are evidence and must not be rewritten in place.  This
module recomputes the deterministic checks and tier decisions in memory so a thin
CLI can write a new artifact and report exactly which tier assignments moved.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

from .gates import decide_tier, run_mechanical_checks
from .provenance import CandidateRecord, normalize_text

REBUILD_VERSION = "tier-gate-order.v1"
HELD_OUT_SOURCE_SPLITS = frozenset(
    {"dev_eval", "eval_frozen", "frozen_eval"}
)


@dataclass(frozen=True)
class TierRebuildSummary:
    total: int
    before_by_tier: dict[str, int]
    after_by_tier: dict[str, int]
    moved: dict[str, int]
    moved_by_reason: dict[str, int]
    moved_candidate_ids: dict[str, tuple[str, ...]]
    decision_reasons: dict[str, int]
    mechanical_failures_by_source_split: dict[str, int]
    mechanical_failure_reasons: dict[str, int]
    duplicate_candidate_ids: tuple[str, ...]
    duplicates: int
    split_leaks: int
    rebuild_version: str = REBUILD_VERSION

    def to_jsonable(self) -> dict[str, object]:
        return {
            "rebuild_version": self.rebuild_version,
            "total": self.total,
            "before_by_tier": dict(sorted(self.before_by_tier.items())),
            "after_by_tier": dict(sorted(self.after_by_tier.items())),
            "moved": dict(sorted(self.moved.items())),
            "moved_by_reason": dict(sorted(self.moved_by_reason.items())),
            "moved_candidate_ids": {
                key: list(values)
                for key, values in sorted(self.moved_candidate_ids.items())
            },
            "decision_reasons": dict(sorted(self.decision_reasons.items())),
            "mechanical_failures_by_source_split": dict(
                sorted(self.mechanical_failures_by_source_split.items())
            ),
            "mechanical_failure_reasons": dict(
                sorted(self.mechanical_failure_reasons.items())
            ),
            "duplicates": self.duplicates,
            "duplicate_candidate_ids": list(self.duplicate_candidate_ids),
            "split_leaks": self.split_leaks,
        }


@dataclass(frozen=True)
class TierRebuildResult:
    records: tuple[CandidateRecord, ...]
    summary: TierRebuildSummary


def read_frozen_ast_families_from_seal(path: str | Path) -> set[str]:
    """Read the hash-only family boundary of a sealed frozen dataset.

    Corpus maintenance must not reopen an already-consumed frozen JSONL merely
    to perform a leak check.  The seal contains only stable hashes and IDs.
    """
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"frozen seal does not exist: {source}")
    try:
        obj = json.loads(source.read_text(encoding="utf-8"))
        if obj.get("state") not in {"sealed", "consumed"}:
            raise ValueError(f"frozen seal is not closed: {source}")
        families = obj["boundary"]["ast_family_id"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid frozen seal {source}: {exc}") from exc
    if not isinstance(families, list) or not all(
        isinstance(value, str) and value for value in families
    ):
        raise ValueError(f"invalid AST-family boundary in {source}")
    return set(families)


def rebuild_tiers(
    records: Sequence[CandidateRecord],
    *,
    frozen_ast_family_ids: Iterable[str] = (),
) -> TierRebuildResult:
    """Re-run mechanical checks and tier decisions without mutating the input.

    Duplicate detection follows the corpus audit contract: the same normalized
    candidate under the same source example is a duplicate.  Exact candidate IDs
    are also guarded.  A non-held-out record whose AST family appears in any
    held-out or frozen record is a split leak.
    """
    held_out_families = {
        record.ast_family_id
        for record in records
        if record.source_split in HELD_OUT_SOURCE_SPLITS and record.ast_family_id
    }
    held_out_families.update(x for x in frozen_ast_family_ids if x)

    before = Counter(record.corpus_tier.value for record in records)
    after: Counter[str] = Counter()
    moved: Counter[str] = Counter()
    moved_by_reason: Counter[str] = Counter()
    moved_candidate_ids: dict[str, list[str]] = {}
    reasons: Counter[str] = Counter()
    mechanical_failures_by_source_split: Counter[str] = Counter()
    mechanical_failure_reasons: Counter[str] = Counter()
    seen_candidate_ids: set[str] = set()
    seen_normalized: set[tuple[str, str]] = set()
    duplicate_count = 0
    duplicate_candidate_ids: list[str] = []
    leak_count = 0
    rebuilt: list[CandidateRecord] = []

    for record in records:
        checks = run_mechanical_checks(
            record.original, record.paraphrase, record.gold_jir
        )
        updated = replace(record, mechanical_checks=checks)
        if not checks.ok:
            mechanical_failures_by_source_split[updated.source_split or "missing"] += 1
            mechanical_failure_reasons.update(checks.failures)

        normalized_key = (
            updated.source_example_id,
            normalize_text(updated.paraphrase),
        )
        duplicate = bool(
            (updated.candidate_id and updated.candidate_id in seen_candidate_ids)
            or (
                all(normalized_key)
                and normalized_key in seen_normalized
            )
        )
        if updated.candidate_id:
            seen_candidate_ids.add(updated.candidate_id)
        if all(normalized_key):
            seen_normalized.add(normalized_key)
        duplicate_count += int(duplicate)
        if duplicate:
            duplicate_candidate_ids.append(updated.candidate_id)

        leaked = bool(
            updated.source_split not in HELD_OUT_SOURCE_SPLITS
            and updated.ast_family_id
            and updated.ast_family_id in held_out_families
        )
        leak_count += int(leaked)

        decision = decide_tier(updated, duplicate=duplicate, leaked=leaked)
        updated = replace(updated, corpus_tier=decision.tier)
        rebuilt.append(updated)

        old_tier = record.corpus_tier.value
        new_tier = decision.tier.value
        after[new_tier] += 1
        if old_tier != new_tier:
            transition = f"{old_tier}->{new_tier}"
            moved[transition] += 1
            moved_candidate_ids.setdefault(transition, []).append(updated.candidate_id)
            primary_reason = decision.reasons[0].split(":", 1)[0]
            moved_by_reason[f"{transition}|{primary_reason}"] += 1
        for reason in decision.reasons:
            reasons[reason.split(":", 1)[0]] += 1

    summary = TierRebuildSummary(
        total=len(records),
        before_by_tier=dict(before),
        after_by_tier=dict(after),
        moved=dict(moved),
        moved_by_reason=dict(moved_by_reason),
        moved_candidate_ids={
            key: tuple(sorted(values)) for key, values in moved_candidate_ids.items()
        },
        decision_reasons=dict(reasons),
        mechanical_failures_by_source_split=dict(mechanical_failures_by_source_split),
        mechanical_failure_reasons=dict(mechanical_failure_reasons),
        duplicates=duplicate_count,
        duplicate_candidate_ids=tuple(sorted(duplicate_candidate_ids)),
        split_leaks=leak_count,
    )
    return TierRebuildResult(records=tuple(rebuilt), summary=summary)
