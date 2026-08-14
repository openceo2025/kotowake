"""Distribution audits for semantic-family-held-out JFLD slices.

Group isolation is the hard safety boundary for a development split.  A
deterministic splitter can satisfy that boundary while still putting one
capability or proof shape almost entirely in one bucket.  This module makes
that second question explicit without changing the assignment algorithm.

The audit is intentionally fail-closed when a caller asks for strata that are
missing.  It never moves a row to repair a distribution, because doing so
would silently trade a useful-looking score for semantic leakage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .adapter import JFLDExample, normalize_jfld_label
from .split import DEV_EVAL, DEV_TUNE, SplitAssignment, proof_tree_family_id


@dataclass(frozen=True)
class BalancePolicy:
    """Required strata for one or more development splits.

    Empty required sets make a report descriptive only.  A positive minimum
    turns the corresponding inventory into a gate.  ``max_proof_dominance``
    is optional because proof families can legitimately be coarse in a small
    corpus; when supplied it is a fraction in ``(0, 1]``.
    """

    required_capabilities: tuple[str, ...] = ()
    required_labels: tuple[str, ...] = ()
    minimum_per_capability: int = 0
    minimum_per_label: int = 0
    minimum_proof_families: int = 0
    max_proof_dominance: float | None = None

    def __post_init__(self) -> None:
        if self.minimum_per_capability < 0 or self.minimum_per_label < 0:
            raise ValueError("minimum stratum counts must be non-negative")
        if self.minimum_proof_families < 0:
            raise ValueError("minimum_proof_families must be non-negative")
        if self.max_proof_dominance is not None and not 0 < self.max_proof_dominance <= 1:
            raise ValueError("max_proof_dominance must be in (0, 1]")


def _counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def _required_violations(
    counts: Mapping[str, int],
    required: Sequence[str],
    minimum: int,
    *,
    name: str,
) -> list[dict[str, Any]]:
    if minimum <= 0 or not required:
        return []
    return [
        {
            "kind": f"missing_{name}",
            "stratum": str(value),
            "actual": int(counts.get(value, 0)),
            "required": minimum,
        }
        for value in sorted(set(required))
        if counts.get(value, 0) < minimum
    ]


def audit_split_balance(
    examples: Sequence[JFLDExample],
    assignment: SplitAssignment,
    *,
    policy: BalancePolicy | None = None,
    splits: Sequence[str] = (DEV_TUNE, DEV_EVAL),
) -> dict[str, Any]:
    """Return deterministic per-split capability/label/proof-shape metrics.

    ``examples`` must be the same collection used to create ``assignment``.
    The function checks that every row is assigned before doing any counting;
    an incomplete assignment is a hard error rather than an apparently
    balanced partial report.
    """

    policy = policy or BalancePolicy()
    requested_splits = tuple(dict.fromkeys(str(split) for split in splits))
    by_id = {example.example_id: example for example in examples}
    missing_assignment = sorted(set(by_id) - set(assignment.by_example))
    unknown_assignment = sorted(set(assignment.by_example) - set(by_id))
    if missing_assignment or unknown_assignment:
        raise ValueError(
            "assignment does not cover examples exactly: "
            f"missing={missing_assignment[:5]} unknown={unknown_assignment[:5]}"
        )

    rows_by_split: dict[str, list[JFLDExample]] = {split: [] for split in requested_splits}
    for example in examples:
        split = assignment.split_of(example.example_id)
        if split in rows_by_split:
            rows_by_split[split].append(example)

    group_sizes = {
        group_id: len(member_ids)
        for group_id, member_ids in assignment.groups.items()
    }
    largest_group_size = max(group_sizes.values(), default=0)
    groups_by_split = _counts(
        assignment.by_group.get(group_id, "") for group_id in assignment.groups
    )
    group_capability_summary: dict[str, dict[str, int]] = {}
    for group_id, member_ids in assignment.groups.items():
        counts = Counter(by_id[member_id].config for member_id in member_ids)
        for capability, count in counts.items():
            summary = group_capability_summary.setdefault(
                capability,
                {"group_count": 0, "largest_group_size": 0},
            )
            summary["group_count"] += 1
            summary["largest_group_size"] = max(summary["largest_group_size"], count)

    split_reports: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, Any]] = []
    for split in requested_splits:
        rows = sorted(rows_by_split[split], key=lambda item: item.example_id)
        capabilities = _counts(example.config for example in rows)
        labels = _counts(normalize_jfld_label(example.label) for example in rows)
        proof_families = _counts(proof_tree_family_id(example.proofs) for example in rows)
        largest_proof_count = max(proof_families.values(), default=0)
        dominance = largest_proof_count / len(rows) if rows else 0.0
        local = _required_violations(
            capabilities,
            policy.required_capabilities,
            policy.minimum_per_capability,
            name="capability",
        )
        local.extend(
            _required_violations(
                labels,
                policy.required_labels,
                policy.minimum_per_label,
                name="label",
            )
        )
        if policy.minimum_proof_families and len(proof_families) < policy.minimum_proof_families:
            local.append(
                {
                    "kind": "too_few_proof_families",
                    "actual": len(proof_families),
                    "required": policy.minimum_proof_families,
                }
            )
        if policy.max_proof_dominance is not None and dominance > policy.max_proof_dominance:
            local.append(
                {
                    "kind": "proof_family_dominance",
                    "actual": dominance,
                    "required_max": policy.max_proof_dominance,
                }
            )
        for violation in local:
            violations.append({"split": split, **violation})
        split_reports[split] = {
            "size": len(rows),
            "capabilities": capabilities,
            "labels": labels,
            "proof_tree_families": proof_families,
            "proof_tree_family_count": len(proof_families),
            "largest_proof_tree_family_count": largest_proof_count,
            "largest_proof_tree_family_fraction": dominance,
            "violations": local,
        }

    return {
        "group_summary": {
            "group_count": len(group_sizes),
            "largest_group_size": largest_group_size,
            "largest_group_fraction": largest_group_size / len(examples) if examples else 0.0,
            "groups_by_split": groups_by_split,
            "by_capability": {
                key: group_capability_summary[key]
                for key in sorted(group_capability_summary)
            },
        },
        "policy": {
            "required_capabilities": list(sorted(set(policy.required_capabilities))),
            "required_labels": list(sorted(set(policy.required_labels))),
            "minimum_per_capability": policy.minimum_per_capability,
            "minimum_per_label": policy.minimum_per_label,
            "minimum_proof_families": policy.minimum_proof_families,
            "max_proof_dominance": policy.max_proof_dominance,
        },
        "splits": split_reports,
        "violations": violations,
        "ok": not violations,
    }


__all__ = ["BalancePolicy", "audit_split_balance"]
