"""Version 4 of the hybrid: requests for sentence frames and the answer from the stored replies.

Many sentences share one frame (「もしそれがAならそれはB」), so each distinct request is
sent once. A first reply (temperature 0) that fails a check of ``frames.check`` is
asked for again a few times, sampled; the most frequent reply that passes is used. A
fact with no passing reply is left out, which can only prove less, and a hypothesis
without one is a failure, as in version 3.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json

from ...v2.fld.formula import FormulaParseError
from .frames import RETRIES, Frame, assemble, body, build, check, retry_bodies
from .marks import symbols
from .solver import Unsupported, decide


CONDITIONS = ("frame", "reframe")
SURFACE = "all"


def _key(frame: Frame) -> str:
    return "f" + sha256(json.dumps(body(frame), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _sentences(question: dict) -> list[str]:
    return [sentence for _, sentence in question["facts"]] + [question["hypothesis"]]


def frame_requests(questions) -> tuple[list[dict], list[dict]]:
    sentences, requests = [], {}
    for q in questions:
        for i, sentence in enumerate(_sentences(q)):
            frame = build(sentence)
            key = None if frame is None or frame.trivial else _key(frame)
            if key is not None:
                requests.setdefault(key, {"id": key, "payload": body(frame)})
            sentences.append({"id": f"{q['id']}#{i:02d}", "frame": None if frame is None else frame.text, "request": key,
                              "marks": [] if frame is None else [[m.predicate, m.negative, m.subject] for m in frame.marks]})
    return sentences, list(requests.values())


def retry_requests(questions, first: dict) -> tuple[list[dict], int]:
    requests, failed = {}, set()
    for q in questions:
        for sentence in _sentences(q):
            frame = build(sentence)
            if frame is None or frame.trivial:
                continue
            key = _key(frame)
            reply = first.get(key)
            if key in failed or (reply is not None and not check(frame, reply)):
                continue
            failed.add(key)
            for n, payload in enumerate(retry_bodies(frame), 1):
                requests[f"{key}r{n}"] = {"id": f"{key}r{n}", "payload": payload}
    return list(requests.values()), len(failed)


def choose(frame: Frame, first: dict, again: dict) -> tuple[str | None, list[str]]:
    """(the reply to use, or None; the checks the first reply failed)."""
    if frame.trivial:
        return "A", []
    key = _key(frame)
    reply = first.get(key)
    failed = ["unreadable"] if reply is None else check(frame, reply)
    if not failed:
        return reply, []
    passing = Counter(r for r in (again.get(f"{key}r{n}") for n in range(1, RETRIES + 1))
                      if r is not None and not check(frame, r))
    return (passing.most_common(1)[0][0] if passing else None), failed


def answer_framed(question: dict, first: dict, again: dict) -> tuple[dict, list]:
    """(label with reason and left-out facts, one formula or None per sentence)."""
    frames = [build(sentence) for sentence in _sentences(question)]
    spelling = symbols(m.predicate for frame in frames if frame is not None for m in frame.marks)
    formulas, dropped, why = [], [], []
    for frame in frames:
        formula, failed = None, ["no predicate found"]
        if frame is not None:
            reply, failed = choose(frame, first, again)
            if reply is not None:
                try:
                    formula = assemble(frame, reply, spelling)
                except FormulaParseError:
                    failed = ["unreadable"]
        formulas.append(formula)
        why.append(failed)
    dropped = [{"fact": i, "failed": why[i]} for i, formula in enumerate(formulas[:-1]) if formula is None]
    if formulas[-1] is None:
        return {"label": None, "reason": f"check: hypothesis {'/'.join(why[-1])}", "dropped": dropped}, formulas
    try:
        label = decide([f for f in formulas[:-1] if f is not None], formulas[-1])
    except Unsupported as error:
        return {"label": None, "reason": f"unsupported: {error}", "dropped": dropped}, formulas
    return {"label": label, "dropped": dropped}, formulas


__all__ = ["CONDITIONS", "SURFACE", "answer_framed", "choose", "frame_requests", "retry_requests"]
