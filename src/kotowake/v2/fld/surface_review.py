"""Independent semantic review for the natural-surface probe.

The P4-111H runner proves that the production converter matches the expected
JIR supplied in the probe.  This module answers a different question: can an
independent, deliberately small surface recognizer recover the same meaning
from the input without reading the expected JIR?  It is intentionally limited
to the explicit fact/question and rule/question forms used by the probe.  A
case outside those forms is rejected rather than guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ...evaluation.v2 import evaluate_jir_prediction
from .surface_probe import SurfaceProbeCase


class SurfaceReviewError(ValueError):
    """Raised when the independent surface contract cannot be established."""


@dataclass(frozen=True)
class SurfaceMeaning:
    predicate: str
    roles: tuple[tuple[str, str], ...]
    truth: str = "真"

    def atom(self) -> str:
        args = ", ".join(f"{role}={value}" for role, value in self.roles)
        return f"{self.predicate}({args})"


_SENTENCE_SPLIT = re.compile(r"[。！？!?]+")
_QUESTION_MARK = re.compile(r"か[？?]?$")
_ACTION_END = re.compile(
    r"(?P<predicate>[一-龥々ぁ-んァ-ヶA-Za-z0-9ー]+?)(?P<ending>した|する|しなかった|しない|したとは限らない)$"
)
_DIRECT = re.compile(
    r"^(?P<subject>.+?)(?:が|は)(?P<object>.+?)を(?P<action>[一-龥々ぁ-んァ-ヶA-Za-z0-9ー]+?(?:した|する|しなかった|しない|したとは限らない))$"
)
_OBJECT_FIRST = re.compile(
    r"^(?P<object>.+?)を(?P<subject>.+?)(?:が|は)(?P<action>[一-龥々ぁ-んァ-ヶA-Za-z0-9ー]+?(?:した|する|しなかった|しない|したとは限らない))$"
)
_CLEFT = re.compile(
    r"^(?P<object>.+?)を(?P<action>[一-龥々ぁ-んァ-ヶA-Za-z0-9ー]+?)のは(?P<subject>.+?)(?:だ|である)$"
)
_TOPIC = re.compile(
    r"^(?P<object>.+?)については(?P<subject>.+?)(?:が|は)(?P<action>[一-龥々ぁ-んァ-ヶA-Za-z0-9ー]+?(?:した|する|しなかった|しない|したとは限らない))$"
)
_CONSEQUENCE = re.compile(
    r"^(?P<object>.+?)を(?P<action>[一-龥々ぁ-んァ-ヶA-Za-z0-9ー]+?(?:した|する|しなかった|しない|したとは限らない))$"
)


def _clean(value: str) -> str:
    return value.strip(" 、,\t\r\n")


def _split_sentences(text: str) -> tuple[str, ...]:
    return tuple(_clean(part) for part in _SENTENCE_SPLIT.split(text) if _clean(part))


def _predicate_action(action: str) -> tuple[str, str]:
    match = _ACTION_END.fullmatch(_clean(action))
    if match is None:
        raise SurfaceReviewError(f"unsupported action form: {action!r}")
    predicate = match.group("predicate")
    ending = match.group("ending")
    if ending in ("しなかった", "しない"):
        return predicate, "偽"
    if ending == "したとは限らない":
        return predicate, "不明"
    return predicate, "真"


def _meaning_from_clause(clause: str) -> SurfaceMeaning:
    clause = _clean(clause)
    for pattern in (_CLEFT, _TOPIC, _DIRECT, _OBJECT_FIRST):
        match = pattern.fullmatch(clause)
        if match is None:
            continue
        predicate, truth = _predicate_action(match.group("action"))
        return SurfaceMeaning(
            predicate=predicate,
            roles=(
                ("主体", _clean(match.group("subject"))),
                ("対象", _clean(match.group("object"))),
            ),
            truth=truth,
        )
    match = _CONSEQUENCE.fullmatch(clause)
    if match is not None:
        predicate, truth = _predicate_action(match.group("action"))
        return SurfaceMeaning(
            predicate=predicate,
            roles=(("対象", _clean(match.group("object"))),),
            truth=truth,
        )
    raise SurfaceReviewError(f"unsupported fact surface: {clause!r}")


def _meaning_from_query(clause: str) -> SurfaceMeaning:
    clause = _clean(_QUESTION_MARK.sub("", _clean(clause)))
    return _meaning_from_clause(clause)


def _meaning_from_consequence(clause: str) -> SurfaceMeaning:
    match = _CONSEQUENCE.fullmatch(_clean(clause))
    if match is None:
        raise SurfaceReviewError(f"unsupported consequence surface: {clause!r}")
    predicate, truth = _predicate_action(match.group("action"))
    if truth != "真":
        raise SurfaceReviewError(f"rule consequence is not positive: {clause!r}")
    return SurfaceMeaning(predicate=predicate, roles=(("対象", _clean(match.group("object"))),))


def derive_surface_jir(text: str) -> str:
    """Derive a minimal JIR document from input only.

    This recognizer intentionally does not inspect a gold/expected document.
    Its output is a review witness, not a production converter.
    """

    sentences = _split_sentences(text)
    if len(sentences) < 2:
        raise SurfaceReviewError("surface review requires a fact and a question")

    question = _meaning_from_query(sentences[-1])
    body = sentences[:-1]
    if len(body) == 2 and "場合" in body[0] and "、" in body[0]:
        # The rule sentence has the form "condition場合、consequence".
        left, right = body[0].split("、", 1)
        if not left.endswith("場合"):
            raise SurfaceReviewError(f"unsupported rule marker: {body[0]!r}")
        condition = _meaning_from_clause(left[: -len("場合")])
        consequence = _meaning_from_consequence(right)
        fact = _meaning_from_clause(body[1])
        return (
            f"規則 R1: もし {condition.atom()} = {condition.truth} ならば "
            f"{consequence.atom()} = 真\n"
            f"事実 F1: {fact.atom()} = {fact.truth}\n"
            f"質問 Q1: {question.atom()} = ?"
        )

    if len(body) != 1:
        raise SurfaceReviewError(f"unsupported sentence count: {len(sentences)}")
    fact = _meaning_from_clause(body[0])
    return (
        f"事実 F1: {fact.atom()} = {fact.truth}\n"
        f"質問 Q1: {question.atom()} = ?"
    )


def review_surface_probe(cases: Iterable[SurfaceProbeCase]) -> dict[str, Any]:
    """Independently derive and compare every case in a probe."""

    items: list[dict[str, Any]] = []
    for case in cases:
        derived = ""
        error = ""
        match = False
        try:
            derived = derive_surface_jir(case.input)
            match = bool(evaluate_jir_prediction(case.expected_jir, derived).content_match)
        except Exception as exc:  # fail closed, retaining the case-level reason
            error = str(exc)
        items.append(
            {
                "case_id": case.case_id,
                "family_id": case.family_id,
                "derived_jir": derived,
                "semantic_match": match,
                "error": error,
            }
        )
    return {
        "reviewer": "kotowake-independent-surface-review.v1",
        "review_status": "independently_reviewed",
        "review_method": "independent_surface_parser_v1",
        "total": len(items),
        "matched": sum(item["semantic_match"] for item in items),
        "errors": sum(bool(item["error"]) for item in items),
        "ok": bool(items) and all(item["semantic_match"] and not item["error"] for item in items),
        "items": items,
    }


__all__ = ["SurfaceMeaning", "SurfaceReviewError", "derive_surface_jir", "review_surface_probe"]
