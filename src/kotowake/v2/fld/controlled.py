"""Deterministic controlled corpus for the limited-domain development loop.

JFLD remains the external formal-logic anchor.  This generator is deliberately
separate: it creates a small, auditable Japanese-surface corpus whose depth,
label, proof-skeleton, and surface-variant coverage can be designed before a
model is evaluated.  The generated rows still pass through the same JIR/AST/
logic/Trace adapter, so conversion failures cannot be hidden.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .adapter import JFLDExample, adapt_jfld_row


CONTROLLED_DATASET = "kotowake-controlled/maintenance-v1"
CONTROLLED_REVISION = "controlled-maintenance-v1"
CONTROLLED_CONFIG_DEPTHS = {
    "D1_minus": 0,
    "D1": 1,
    "D3": 3,
    "D8": 8,
}
CONTROLLED_LABELS = ("PROVED", "DISPROVED", "UNKNOWN")


@dataclass(frozen=True)
class ControlledCorpusSpec:
    """Shape of a generated development corpus.

    A proof family is shared by all depths and surface variants inside one
    family, so the splitter keeps that family together.  The branch width is
    the family discriminator; it is not a model feature or a gold shortcut.
    """

    families: int = 20
    surface_variants: int = 2

    def __post_init__(self) -> None:
        if self.families <= 0:
            raise ValueError("families must be positive")
        if self.surface_variants <= 0:
            raise ValueError("surface_variants must be positive")


def _atom(predicate: str, term: str) -> str:
    return f"{{{predicate}}}{{{term}}}"


def _conjunction(atoms: Iterable[str]) -> str:
    values = tuple(atoms)
    if not values:
        raise ValueError("a conjunction needs at least one atom")
    return " & ".join(values)


def _proof_skeleton(branch_width: int, *, unknown: bool) -> str:
    refs = " & ".join(f"fact{index}" for index in range(1, branch_width + 1))
    target = "alternative" if unknown else "hypothesis"
    return f"{refs} -> {target}"


def _surface_text(family: int, config: str, variant: int, *, hypothesis: bool) -> str:
    entity = f"設備{family:02d}-{config}-{variant}"
    if hypothesis:
        if variant % 4 == 0:
            return f"{entity}の最終状態を判定する。"
        if variant % 4 == 1:
            return f"最終状態が正常かどうかを{entity}について判定する。"
        if variant % 4 == 2:
            return f"{entity}について、最終状態を確認できるか判定する。"
        return f"判定対象を{entity}とし、最終状態を確認する。"
    if variant % 4 == 0:
        return f"{entity}について点検記録を確認した。"
    if variant % 4 == 1:
        return f"点検記録を確認した対象は{entity}である。"
    if variant % 4 == 2:
        return f"{entity}の点検結果を確認済みとして記録した。"
    return f"確認対象として記録した設備は{entity}である。"


def _row_formulas(
    *,
    family: int,
    config: str,
    label: str,
    variant: int,
) -> tuple[tuple[str, ...], str, str]:
    depth = CONTROLLED_CONFIG_DEPTHS[config]
    term = f"e{family}_{variant}"
    stem = f"c{family}_{config}_{variant}"
    goal = _atom(f"{stem}_goal", term)
    branch_width = family + 1
    base_atoms = tuple(
        _atom(f"{stem}_base{index}", term)
        for index in range(1, branch_width + 1)
    )

    if depth == 0:
        distractors = tuple(
            _atom(f"{stem}_distractor{index}", term)
            for index in range(1, min(branch_width, 4) + 1)
        )
        if label == "PROVED":
            formulas = (goal, *distractors)
        elif label == "DISPROVED":
            # The query is ``¬goal`` for DISPROVED.  Keep ``goal`` as a fact
            # so the symbolic engine derives the negative query as false.
            formulas = (goal, *distractors)
        else:
            formulas = (_atom(f"{stem}_unknown", term), *distractors)
        hypothesis = goal
        return formulas, hypothesis, _proof_skeleton(branch_width, unknown=label == "UNKNOWN")

    stages = tuple(
        _atom(f"{stem}_stage{index}", term)
        for index in range(1, depth)
    )
    targets = (*stages, goal)
    rule_formulas: list[str] = []
    rule_formulas.append(f"{_conjunction(base_atoms)} -> {targets[0]}")
    for left, right in zip(targets, targets[1:]):
        rule_formulas.append(f"{left} -> {right}")

    # UNKNOWN intentionally omits exactly one base fact.  The rules remain in
    # the document, but the chain cannot reach the goal, so the query is truly
    # unknown rather than a label-only shortcut.
    available_bases = base_atoms if label != "UNKNOWN" else base_atoms[:-1]
    if not available_bases:
        available_bases = (_atom(f"{stem}_unrelated", term),)
    formulas = tuple(rule_formulas) + tuple(available_bases)
    return formulas, goal, _proof_skeleton(branch_width, unknown=label == "UNKNOWN")


def _raw_row(
    *,
    family: int,
    config: str,
    label: str,
    variant: int,
) -> dict[str, Any]:
    formulas, hypothesis, proof = _row_formulas(
        family=family,
        config=config,
        label=label,
        variant=variant,
    )
    fact_text = " ".join(
        f"fact{index}: {formula}" for index, formula in enumerate(formulas, 1)
    )
    return {
        "facts": _surface_text(family, config, variant, hypothesis=False),
        "hypothesis": _surface_text(family, config, variant, hypothesis=True),
        "facts_formula": fact_text,
        "hypothesis_formula": hypothesis if label != "DISPROVED" else f"¬{hypothesis}",
        "proofs_formula": [proof],
        "world_assump_label": label,
    }


def generate_controlled_examples(
    spec: ControlledCorpusSpec | None = None,
) -> tuple[JFLDExample, ...]:
    """Generate and validate deterministic controlled examples.

    Every row is run through ``adapt_jfld_row``.  A conversion label mismatch
    is an exception, not a row that can silently enter the corpus.
    """

    spec = spec or ControlledCorpusSpec()
    examples: list[JFLDExample] = []
    row_index = 0
    for family in range(spec.families):
        for config in CONTROLLED_CONFIG_DEPTHS:
            for label in CONTROLLED_LABELS:
                for variant in range(spec.surface_variants):
                    example = adapt_jfld_row(
                        _raw_row(
                            family=family,
                            config=config,
                            label=label,
                            variant=variant,
                        ),
                        config=config,
                        split="controlled",
                        row_index=row_index,
                        dataset_revision=CONTROLLED_REVISION,
                        dataset=CONTROLLED_DATASET,
                    )
                    if example.conversion_issues:
                        raise ValueError(
                            f"controlled row {row_index} conversion mismatch: "
                            f"{example.conversion_issues}"
                        )
                    examples.append(example)
                    row_index += 1
    return tuple(examples)


__all__ = [
    "CONTROLLED_CONFIG_DEPTHS",
    "CONTROLLED_DATASET",
    "CONTROLLED_LABELS",
    "CONTROLLED_REVISION",
    "ControlledCorpusSpec",
    "generate_controlled_examples",
]
