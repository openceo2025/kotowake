"""Semantic-family-held-out splitting for adapted JFLD rows."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Iterable, Mapping, Sequence

from ..corpus.provenance import normalize_text
from ..corpus.splits import (
    DEV_EVAL,
    DEV_TUNE,
    FROZEN_EVAL,
    TRAIN,
    GroupItem,
    SplitAssignment,
    assign_splits,
    build_groups,
    check_overlap,
)
from .adapter import JFLDExample
from .formula import canonical_formula


_STEP_SEPARATOR = re.compile(r"\s*;\s*")
_STEP_ARROW = re.compile(r"\s*(?:->|→)\s*")


def _digest(prefix: str, text: str) -> str:
    return f"{prefix}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}"


def proof_tree_family_id(proofs: Iterable[str]) -> str:
    """Hash proof topology, ignoring concrete fact/intermediate IDs."""

    shape: list[str] = []
    for proof in proofs:
        for step in _STEP_SEPARATOR.split(str(proof)):
            step = step.strip()
            if not step:
                continue
            sides = _STEP_ARROW.split(step, maxsplit=1)
            if len(sides) != 2:
                shape.append("malformed")
                continue
            left, right = sides
            refs = [item.strip() for item in re.split(r"\s*&\s*", left) if item.strip()]
            target = right.split(":", 1)[0].strip().lower()
            target_kind = "H" if target == "hypothesis" else "I" if target.startswith("int") else "F"
            shape.append(f"step:{len(refs)}:{target_kind}")
    return _digest("proof", "|".join(shape) or "empty")


def template_family_id(example: JFLDExample) -> str:
    """Hash the normalized formula tree used as a surface/template family."""

    # ``ast_family_id`` is structural_signature over the same ordered source
    # roots.  Include label-independent proof topology and depth-free source
    # layout so a label reversal is kept in the same family and can be tested
    # as an adversarial pair.
    return _digest(
        "template",
        "|".join((example.ast_family_id, proof_tree_family_id(example.proofs))),
    )


def _exact_ast_family_id(example: JFLDExample) -> str:
    parts = sorted(str(formula_id) for formula_id in example.fact_formula_ids)
    parts.append(canonical_formula(example.hypothesis_formula))
    return _digest("ast", "|".join(parts))


def group_item(example: JFLDExample) -> GroupItem:
    """Project an adapted row into the repository's deterministic splitter."""

    return GroupItem(
        example_id=example.example_id,
        root_example_id=example.example_id,
        ast_family_id=_exact_ast_family_id(example),
        input_text=example.input,
        capability=example.config,
        predicates=tuple(sorted({example.predicate_signature})),
        normalized_input=normalize_text(example.input),
        proof_tree_family_id=proof_tree_family_id(example.proofs),
        template_family_id=template_family_id(example),
        predicate_signature=example.predicate_signature,
    )


def assign_jfld_splits(
    examples: Sequence[JFLDExample],
    *,
    ratios: Mapping[str, float] | None = None,
) -> SplitAssignment:
    """Assign whole semantic groups to train/dev_tune/dev_eval/frozen_eval.

    Rows from the manifest-pinned source ``test`` split are external-only and
    pin their complete semantic group to ``frozen_eval``.  If a source test
    row shares a root/family/proof/template/signature with a train or
    validation row, the entire connected component is pinned; it is never
    silently allowed to leak into development.
    """

    examples = tuple(examples)
    items = tuple(group_item(example) for example in examples)
    groups = build_groups(items)
    by_id = {example.example_id: example for example in examples}
    pinned_groups = {
        group_id
        for group_id, member_ids in groups.items()
        if any(by_id[member_id].source_split == "test" for member_id in member_ids)
    }
    free_items = [
        item
        for item in items
        if next(group for group, members in groups.items() if item.example_id in members)
        not in pinned_groups
    ]
    free_assignment = assign_splits(
        free_items,
        ratios=ratios or {TRAIN: 0.7, DEV_TUNE: 0.15, DEV_EVAL: 0.15},
    )

    by_group = dict(free_assignment.by_group)
    by_group.update({group_id: FROZEN_EVAL for group_id in pinned_groups})
    by_example: dict[str, str] = {}
    for group_id, member_ids in groups.items():
        for example_id in member_ids:
            by_example[example_id] = by_group[group_id]

    capability_distribution: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for example in examples:
        capability_distribution[by_example[example.example_id]][example.config] += 1
    return SplitAssignment(
        by_group=by_group,
        by_example=by_example,
        groups=groups,
        capability_distribution={
            split: dict(sorted(values.items()))
            for split, values in sorted(capability_distribution.items())
        },
    )


def split_jfld_examples(
    examples: Sequence[JFLDExample],
    *,
    ratios: Mapping[str, float] | None = None,
) -> dict[str, tuple[JFLDExample, ...]]:
    assignment = assign_jfld_splits(examples, ratios=ratios)
    buckets: dict[str, list[JFLDExample]] = defaultdict(list)
    by_id = {example.example_id: example for example in examples}
    for example_id, split in assignment.by_example.items():
        buckets[split].append(by_id[example_id])
    return {
        split: tuple(sorted(items, key=lambda item: item.example_id))
        for split, items in sorted(buckets.items())
    }


def semantic_split_overlap(
    examples: Sequence[JFLDExample],
    assignment: SplitAssignment,
) -> dict[str, dict[str, list[str]]]:
    """Return the zero-overlap audit for all family keys used by P4-111."""

    rows: dict[str, list[dict[str, str]]] = {
        TRAIN: [],
        DEV_TUNE: [],
        DEV_EVAL: [],
        FROZEN_EVAL: [],
    }
    for example in examples:
        item = group_item(example)
        rows[assignment.split_of(example.example_id)].append(
            {
                "candidate_id": example.example_id,
                "normalized_input": normalize_text(example.input),
                "root_example_id": item.root,
                "ast_family_id": item.ast_family_id,
                "proof_tree_family_id": item.proof_tree_family_id,
                "template_family_id": item.template_family_id,
                "predicate_signature": item.predicate_signature,
            }
        )
    pairs = (
        (TRAIN, DEV_EVAL),
        (TRAIN, FROZEN_EVAL),
        (DEV_EVAL, FROZEN_EVAL),
    )
    report = check_overlap(rows, must_be_disjoint=pairs)
    return report


def assert_semantic_split_isolated(
    examples: Sequence[JFLDExample],
    assignment: SplitAssignment,
) -> None:
    overlap = semantic_split_overlap(examples, assignment)
    problems = {
        pair: values for pair, values in overlap.items() if values
    }
    if problems:
        raise ValueError(f"JFLD semantic split overlap: {problems}")


__all__ = [
    "assert_semantic_split_isolated",
    "assign_jfld_splits",
    "group_item",
    "proof_tree_family_id",
    "semantic_split_overlap",
    "split_jfld_examples",
    "template_family_id",
]
