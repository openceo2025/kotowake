"""Scripted dialogues with the fact each user line states and the action each checkpoint expects.

Kinds: ``complete`` (all facts, then a question), ``missing`` (the one needed name
is never taught; the system should ask, then the user replies with only the name),
``choice`` (two or more individuals fit with different names; the system should ask
which, then the user picks one), ``correction`` (a wrong ownership is taught, then
retracted and replaced; the question needs the corrected fact). Teaching and question
lines use H1's S1 wording; only corrections and replies are new.
"""

from __future__ import annotations

import random

from ..h1 import surfaces as s1
from ..r3j.worlds import holdout_structures, random_query_rows
from ..research_data.generate import structures
from ..research_data.world_reference import evaluate_world


KINDS = ("complete", "missing", "choice", "correction")
NAMES = ("ミナ", "ソウ")
OPENING = "これから、いくつかの個体について話します。名前は『{first}』か『{second}』のどちらかです。"
ACK = "分かりました。"
CORRECTION_START = "訂正します。"
NOT_OWNS = "『{owned}』と呼ばれる個体を持っているのは、『{owner}』と呼ばれる個体ではありません。"
OWNS_FIX = "『{owned}』と呼ばれる個体を持っているのは、『{owner}』と呼ばれる個体です。"
ASK_NAME = "『{label}』と呼ばれる個体の名前が、まだ分かりません。教えてください。"
REPLY_NAME = "『{name}』です。"
ASK_WHICH = "当てはまる個体が複数います（{labels}）。どの個体のことですか？"
REPLY_CHOICE = "『{label}』のほうです。"


def _refs(world: dict, query: dict) -> list[str]:
    return list(evaluate_world(world, query).refs)


def _answer(world: dict, query: dict) -> dict:
    answer = evaluate_world(world, query)
    return {"action": "answer", "name": answer.names[0]} if len(answer.names) == 1 else {"action": "ask_which"}


def _teaching(world: dict, rng: random.Random, skip_name=None, edges=None) -> list[list[tuple[str, tuple]]]:
    labels = {e["id"]: e["label"] for e in world["entities"]}
    facts = [(rng.choice(s1.NAME_TEMPLATES).format(label=e["label"], name=e["name"]), ("name", e["label"], e["name"]))
             for e in world["entities"] if e["id"] != skip_name]
    facts += [(rng.choice(s1.OWNERSHIP_TEMPLATES).format(owner=labels[a], owned=labels[b]), ("owns", labels[a], labels[b]))
              for a, b in (edges if edges is not None else world["edges"])]
    rng.shuffle(facts)
    turns, index = [], 0
    while index < len(facts):
        size = rng.choice((3, 4))
        turns.append(facts[index:index + size])
        index += size
    return turns


def _question(world: dict, query: dict) -> list[tuple[str, tuple]]:
    labels = {e["id"]: e["label"] for e in world["entities"]}
    lines = [(s1.ANCHOR.format(label=labels[query["anchor"]]), ("anchor", labels[query["anchor"]])),
             (s1.HOPS.format(hops=query["hops"]), ("hops", query["hops"]))]
    if query["focus"] is not None:
        lines.append((s1.FOCUS.format(label=labels[query["focus"]]), ("focus", labels[query["focus"]])))
    return lines + [(s1.QUESTION, ("other",))]


def _user(lines, context=None) -> dict:
    return {"role": "user", "lines": [text for text, _ in lines], "facts": [list(f) for _, f in lines],
            "context": context}


def _system(text: str, expect: dict | None = None) -> dict:
    return {"role": "system", "text": text, "expect": expect}


def _dialogue(kind: str, row: dict, rng: random.Random) -> list[dict] | None:
    world, query = row["world"], row["query"]
    labels = {e["id"]: e["label"] for e in world["entities"]}
    names = {e["id"]: e["name"] for e in world["entities"]}
    refs = _refs(world, query)
    first, second = world["name_domain"]
    opening = [(OPENING.format(first=first, second=second), ("other",))]
    turns = []
    if kind == "complete":
        teaching = _teaching(world, rng)
        expect = _answer(world, query)
    elif kind == "missing":
        if len(refs) != 1:
            return None
        target = refs[0]
        teaching = _teaching(world, rng, skip_name=target)
        expect = {"action": "ask_name", "about": labels[target]}
    elif kind == "choice":
        if len({names[r] for r in refs}) < 2:
            return None
        teaching = _teaching(world, rng)
        expect = {"action": "ask_which"}
    else:
        if len(refs) != 1 or query["hops"] < 1:
            return None
        target = refs[0]
        owners = [a for a, b in world["edges"] if b == target and target in _refs(world, dict(query, focus=None))]
        owners = [a for a in owners if a in _refs(world, dict(query, hops=query["hops"] - 1, focus=None))]
        if not owners:
            return None
        right = owners[0]
        expect = _answer(world, query)
        wrong = None
        for candidate in rng.sample([e["id"] for e in world["entities"]], 6):
            if candidate in (right, target) or [candidate, target] in world["edges"]:
                continue
            edges = [e for e in world["edges"] if e != [right, target]] + [[candidate, target]]
            try:
                before = _answer(dict(world, edges=edges), query)
            except ValueError:
                before = None
            if before != expect:
                wrong = candidate
                break
        if wrong is None:
            return None
        taught = [e for e in world["edges"] if e != [right, target]] + [[wrong, target]]
        teaching = _teaching(world, rng, edges=taught)
    turns.append(_user(opening + teaching[0]))
    for chunk in teaching[1:]:
        turns += [_system(ACK), _user(chunk)]
    if kind == "correction":
        fix = [(CORRECTION_START, ("other",)),
               (NOT_OWNS.format(owned=labels[target], owner=labels[wrong]), ("not_owns", labels[wrong], labels[target])),
               (OWNS_FIX.format(owned=labels[target], owner=labels[right]), ("owns", labels[right], labels[target]))]
        turns += [_system(ACK), _user(fix)]
    turns += [_system(ACK), _user(_question(world, query))]
    if kind == "missing":
        ask = ASK_NAME.format(label=labels[target])
        turns += [_system(ask, expect),
                  _user([(REPLY_NAME.format(name=names[target]), ("name", labels[target], names[target]))], context=ask),
                  _system("", {"action": "answer", "name": names[target]})]
    elif kind == "choice":
        picked = rng.choice([r for r in refs])
        ask = ASK_WHICH.format(labels="、".join(f"『{labels[r]}』" for r in refs))
        turns += [_system(ask, expect),
                  _user([(REPLY_CHOICE.format(label=labels[picked]), ("focus", labels[picked]))], context=ask),
                  _system("", {"action": "answer", "name": names[picked]})]
    else:
        turns.append(_system("", expect))
    return turns


def build_dialogues(seed: int, per_kind: int) -> list[dict]:
    available = tuple(structures()[:40]) + tuple(holdout_structures())
    rows = random_query_rows(available, NAMES, 3, seed, "h3")
    random.Random(seed).shuffle(rows)
    dialogues, counts = [], {kind: 0 for kind in KINDS}
    for index, row in enumerate(rows):
        for kind in KINDS:
            if counts[kind] >= per_kind:
                continue
            turns = _dialogue(kind, row, random.Random(f"{seed}:{index}:{kind}"))
            if turns is not None:
                dialogues.append({"id": f"{kind}-{counts[kind]:03d}", "kind": kind, "names": row["world"]["name_domain"],
                                  "turns": turns})
                counts[kind] += 1
                break
        if all(count >= per_kind for count in counts.values()):
            break
    if any(count < per_kind for count in counts.values()):
        raise ValueError(f"not enough worlds for every kind: {counts}")
    return dialogues


__all__ = ["KINDS", "NAMES", "build_dialogues"]
