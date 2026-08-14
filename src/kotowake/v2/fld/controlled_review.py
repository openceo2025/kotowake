"""Independent mechanical review of controlled-corpus surface variants."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from ..corpus.provenance import normalize_text
from .adapter import JFLDExample


_ENTITY_RE = re.compile(
    r"設備(?P<family>\d+)-(?P<config>D1_minus|D1|D3|D8)-(?P<variant>\d+)"
)
_FORBIDDEN_SURFACE_MARKERS = frozenset(
    {"PROVED", "DISPROVED", "UNKNOWN", "{", "}", "fact1:"}
)


@dataclass(frozen=True)
class SurfaceReviewPolicy:
    """Mechanical surface contract, independent of the generator templates."""

    expected_variants: tuple[int, ...] = (0, 1, 2, 3)

    def __post_init__(self) -> None:
        if not self.expected_variants:
            raise ValueError("expected_variants must not be empty")
        if len(set(self.expected_variants)) != len(self.expected_variants):
            raise ValueError("expected_variants must be unique")
        if any(variant < 0 for variant in self.expected_variants):
            raise ValueError("expected_variants must be non-negative")


def review_controlled_surface(
    examples: Sequence[JFLDExample],
    *,
    policy: SurfaceReviewPolicy | None = None,
) -> dict[str, Any]:
    """Review entity binding, variant coverage, and surface hygiene.

    The reviewer does not import or call the controlled generator.  It infers
    the family/config/variant token from the natural-language input and checks
    an independent contract.  It therefore catches duplicated or malformed
    surface variants even when the generator itself reports success.
    """

    policy = policy or SurfaceReviewPolicy()
    issues: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], dict[int, list[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    variant_counts: Counter[int] = Counter()
    for example in sorted(examples, key=lambda item: item.example_id):
        input_text = str(example.input)
        parts = input_text.split("\n仮説: ", 1)
        if len(parts) != 2 or not all(part.strip() for part in parts):
            issues.append(
                {
                    "kind": "surface_shape",
                    "example_id": example.example_id,
                    "message": "input must contain non-empty facts and hypothesis parts",
                }
            )
            continue
        facts_text, hypothesis_text = parts
        facts_entities = list(_ENTITY_RE.finditer(facts_text))
        hypothesis_entities = list(_ENTITY_RE.finditer(hypothesis_text))
        if len(facts_entities) != 1 or len(hypothesis_entities) != 1:
            issues.append(
                {
                    "kind": "entity_binding_count",
                    "example_id": example.example_id,
                    "facts_count": len(facts_entities),
                    "hypothesis_count": len(hypothesis_entities),
                }
            )
            continue
        facts_entity = facts_entities[0].groupdict()
        hypothesis_entity = hypothesis_entities[0].groupdict()
        if facts_entity != hypothesis_entity:
            issues.append(
                {
                    "kind": "entity_binding_mismatch",
                    "example_id": example.example_id,
                    "facts": facts_entity,
                    "hypothesis": hypothesis_entity,
                }
            )
            continue
        family = facts_entity["family"]
        config = facts_entity["config"]
        variant = int(facts_entity["variant"])
        if config != example.config:
            issues.append(
                {
                    "kind": "config_mismatch",
                    "example_id": example.example_id,
                    "surface_config": config,
                    "metadata_config": example.config,
                }
            )
        for marker in _FORBIDDEN_SURFACE_MARKERS:
            if marker in input_text:
                issues.append(
                    {
                        "kind": "forbidden_surface_marker",
                        "example_id": example.example_id,
                        "marker": marker,
                    }
                )
        key = (family, config, example.label)
        normalized = normalize_text(input_text)
        groups[key][variant].append((example.example_id, normalized))
        variant_counts[variant] += 1

    expected = set(policy.expected_variants)
    duplicate_variants: list[dict[str, Any]] = []
    missing_variants: list[dict[str, Any]] = []
    for key in sorted(groups):
        variants = groups[key]
        missing = sorted(expected - set(variants))
        if missing:
            missing_variants.append(
                {"group": list(key), "missing_variants": missing}
            )
        seen: dict[str, tuple[int, str]] = {}
        for variant in sorted(variants):
            for example_id, normalized in variants[variant]:
                previous = seen.get(normalized)
                if previous is not None and previous[0] != variant:
                    duplicate_variants.append(
                        {
                            "group": list(key),
                            "normalized_input": normalized,
                            "first": {"variant": previous[0], "example_id": previous[1]},
                            "second": {"variant": variant, "example_id": example_id},
                        }
                    )
                else:
                    seen[normalized] = (variant, example_id)

    for item in missing_variants:
        issues.append({"kind": "missing_surface_variant", **item})
    for item in duplicate_variants:
        issues.append({"kind": "duplicate_surface_variant", **item})

    return {
        "policy": {"expected_variants": list(policy.expected_variants)},
        "example_count": len(examples),
        "semantic_group_count": len(groups),
        "variant_counts": dict(sorted(variant_counts.items())),
        "missing_variants": missing_variants,
        "duplicate_variants": duplicate_variants,
        "issues": issues,
        "ok": not issues,
    }


__all__ = ["SurfaceReviewPolicy", "review_controlled_surface"]
