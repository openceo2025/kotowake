"""Answers from one-line facts, without the synthetic task's size constraints.

H1's route rejected any reading that did not have exactly six named individuals,
five ownership links and no cycle. Those are properties of the generator, not
of the text, and a chat has nothing like them. Here the only assumptions are the
ones the text states: names come from the two declared values, the ownership list
is complete, and the question needs one starting point and one step count.

A question that cannot be answered as read returns a flag instead of a guess:
QUESTION_UNCLEAR, NO_REFERENT, MISSING_NAME, CONTRADICTION or TOO_UNCERTAIN.
Following links is plain set arithmetic; the name distribution over the reached
individuals is computed by the R1 compiler and exact inference, as in H1.
"""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from itertools import product

from ..connection import ProgramBatch, ProgramCandidate, evaluate_program_batch
from ..r3g.route import MAX_ASSIGNMENTS, MAX_COMPILE_CELLS, MAX_TOTAL_ASSIGNMENTS, _meaning_program
from .views import plain_text


ANSWERS = ("ANSWER", "CLARIFY")
MAX_READINGS = 64


def answer_from_facts(keys, domain, row_id: str) -> dict:
    """Route one reading of the whole question. ``keys`` are fact keys; ("other",) is ignored."""
    keys = [key for key in keys if key[0] != "other"]
    anchors = sorted({key[1] for key in keys if key[0] == "anchor"})
    steps = sorted({key[1] for key in keys if key[0] == "hops"})
    focus = sorted({key[1] for key in keys if key[0] == "focus"})
    if len(anchors) != 1 or len(steps) != 1 or len(focus) > 1:
        return {"route": "QUESTION_UNCLEAR", "answer": None,
                "detail": {"anchor": anchors, "hops": steps, "focus": focus}}
    names: dict[str, set] = {}
    for key in keys:
        if key[0] == "name":
            names.setdefault(key[1], set()).add(key[2])
    edges = {(key[1], key[2]) for key in keys if key[0] == "owns"}
    frontier = {anchors[0]}
    for _ in range(steps[0]):
        frontier = {owned for owner, owned in edges if owner in frontier}
    if focus:
        frontier &= set(focus)
    if not frontier:
        return {"route": "NO_REFERENT", "answer": None}
    targets = sorted(frontier)
    conflicted = {target: sorted(names[target]) for target in targets if len(names.get(target, ())) > 1}
    if conflicted:
        return {"route": "CONTRADICTION", "answer": None, "detail": conflicted}
    missing = [target for target in targets if not names.get(target)]
    if missing:
        return {"route": "MISSING_NAME", "answer": None, "detail": missing}
    world = {"entities": [{"id": f"t{index}", "label": target, "name": next(iter(names[target]))}
                          for index, target in enumerate(targets)],
             "edges": [], "name_domain": list(domain)}
    candidates = tuple(
        ProgramCandidate(f"target-{sha256(target.encode('utf-8')).hexdigest()[:16]}",
                         _meaning_program(row_id, world, f"t{index}"), Fraction(1, len(targets)))
        for index, target in enumerate(targets))
    result = evaluate_program_batch(ProgramBatch(row_id, candidates, True),
                                    max_compile_cells=MAX_COMPILE_CELLS,
                                    max_assignments=MAX_ASSIGNMENTS,
                                    max_total_assignments=MAX_TOTAL_ASSIGNMENTS)
    mixture = result.mixture
    reached = {target: next(iter(names[target])) for target in targets}
    if mixture is None or mixture.route.value not in ANSWERS:
        return {"route": "TOO_UNCERTAIN", "answer": None,
                "detail": None if mixture is None else mixture.route.value}
    if mixture.route.value == "ANSWER":
        return {"route": "ANSWER", "answer": mixture.answer.value, "reached": reached}
    return {"route": "CLARIFY", "answer": None, "reached": reached, "reason": "several_individuals"}


def combine(line_readings, domain, row_id: str) -> dict:
    """Answer under every combination of the readings kept per line.

    Combinations under which the question cannot be answered (no referent, a
    missing or conflicting name, an unclear question) are set aside when another
    combination can be answered: the record and the question are presumed to make
    sense. If the answerable combinations all give one name, answer it; otherwise
    ask, naming the lines whose reading changes the answer.
    """
    open_lines = [index for index, readings in enumerate(line_readings) if len(readings) > 1]
    total = 1
    for index in open_lines:
        total *= len(line_readings[index])
    if total > MAX_READINGS:
        return {"route": "TOO_UNCERTAIN", "answer": None, "open_lines": open_lines, "readings": total}
    results = [(combo, answer_from_facts(combo, domain, row_id)) for combo in product(*line_readings)]
    usable = [(combo, result) for combo, result in results if result["route"] in ANSWERS]
    base = {"open_lines": open_lines, "readings": total, "usable": len(usable)}
    if not usable:
        return {**results[0][1], **base}
    outcomes = {(result["route"], result["answer"]) for _, result in usable}
    if len(outcomes) == 1 and next(iter(outcomes))[0] == "ANSWER":
        return {"route": "ANSWER", "answer": next(iter(outcomes))[1], **base}
    deciding = []
    for index in open_lines:
        by_reading = {}
        for combo, result in usable:
            by_reading.setdefault(combo[index], set()).add((result["route"], result["answer"]))
        if len({frozenset(value) for value in by_reading.values()}) > 1:
            deciding.append(index)
    reason = "reading" if deciding else "several_individuals"
    reached = usable[0][1].get("reached") if reason == "several_individuals" else None
    return {"route": "CLARIFY", "answer": None, "reason": reason, "deciding_lines": deciding,
            "reached": reached, **base}


def question_text(result: dict, lines: list[str], line_readings) -> str | None:
    """What the system would ask the user. Templated; no model writes it."""
    route = result["route"]
    if route == "ANSWER":
        return None
    if route == "CLARIFY" and result.get("reason") == "reading":
        parts = []
        for index in result["deciding_lines"]:
            options = "、それとも".join(plain_text(key) for key in line_readings[index])
            parts.append(f"「{lines[index].lstrip('・')}」は、{options}、という意味ですか？")
        return "この文の読み方で答えが変わります。" + "".join(parts)
    if route == "CLARIFY":
        reached = "、".join(f"『{label}』は『{name}』" for label, name in (result.get("reached") or {}).items())
        return f"当てはまる個体が複数いて、名前が分かれます（{reached}）。どの個体のことですか？"
    if route == "MISSING_NAME":
        return "".join(f"『{label}』の名前が記録から読み取れません。" for label in result["detail"]) + "名前を教えてください。"
    if route == "CONTRADICTION":
        return "".join(f"『{label}』の名前が記録の中で食い違っています（{'と'.join(f'『{n}』' for n in values)}）。"
                       for label, values in result["detail"].items()) + "どちらが正しいですか？"
    if route == "NO_REFERENT":
        return "条件に当てはまる個体が、記録の中に見つかりません。"
    if route == "QUESTION_UNCLEAR":
        return "質問の、たどり始める個体か、たどる回数を読み取れませんでした。"
    return "読み方の定まらない文が多すぎて、答えを決められません。"


__all__ = ["ANSWERS", "MAX_READINGS", "answer_from_facts", "combine", "question_text"]
