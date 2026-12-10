"""H3 stages in WSL2: write the dialogue requests, score stored replies.

Checkpoint ids are ``<dialogue>#c<turn>``; line ids are ``<dialogue>#t<turn>l<line>``.
For every checkpoint the history holds the ideal system replies (teacher forcing),
so an early failure does not leak into later checkpoints.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from ..h1b.general import answer_from_facts
from ..research_data.seal import write_new
from .dialogues import build_dialogues
from .reader import (QUOTE, READ_VERSION, READ_VERSIONS, SYSTEM, act_body, parse_action, parse_reading,
                     parse_reasoned_action, read_body, reason_body)


CONTRACT = "h3-dialogue.1"
SETS = {"dev": {"seed": 20261210, "per_kind": 5}, "eval": {"seed": 20261211, "per_kind": 20}}
MIN_GAIN = Fraction(1, 10)
ALONE = ("alone", "alone_reasoned")
ARMS = ALONE + ("hybrid",)


def _line(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def inventory(dialogue: dict) -> tuple[list[str], list[str]]:
    names = list(dialogue["names"])
    quoted = [q for turn in dialogue["turns"] if turn["role"] == "user" for line in turn["lines"]
              for q in QUOTE.findall(line)]
    return [q for q in dict.fromkeys(quoted) if q not in names], names


def history(dialogue: dict, upto: int) -> list[dict]:
    messages = []
    for turn in dialogue["turns"][:upto]:
        if turn["role"] == "user":
            messages.append({"role": "user", "content": "\n".join(turn["lines"])})
        else:
            messages.append({"role": "assistant", "content": turn["text"]})
    return messages


def prepare(root: Path, output: Path, which: str = "dev", read_version: str = READ_VERSION) -> dict:
    root, output = Path(root).resolve(), Path(output).resolve()
    dialogues = build_dialogues(**SETS[which])
    act, reason, read = [], [], []
    for dialogue in dialogues:
        labels, names = inventory(dialogue)
        for index, turn in enumerate(dialogue["turns"]):
            if turn["role"] == "system" and turn["expect"] is not None:
                act.append({"id": f"{dialogue['id']}#c{index:02d}",
                            "payload": act_body(history(dialogue, index), labels, names)})
                reason.append({"id": f"{dialogue['id']}#c{index:02d}", "payload": reason_body(history(dialogue, index))})
            if turn["role"] == "user":
                read += [{"id": f"{dialogue['id']}#t{index:02d}l{j:02d}",
                          "payload": read_body(line, labels, names, turn["context"], read_version)}
                         for j, line in enumerate(turn["lines"])]
    prompts = {**SYSTEM, "read": READ_VERSIONS[read_version]}
    settings = {"contract": CONTRACT, "set": which, **SETS[which], "read_version": read_version,
                "dialogues": len(dialogues), "checkpoints": len(act), "lines": len(read), "system_prompts": prompts,
                "r2_splits_read": []}
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "settings.json", (json.dumps(settings, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    write_new(output / "dialogues.jsonl", b"".join(_line(d) for d in dialogues))
    write_new(output / "requests-act-all.jsonl", b"".join(_line(r) for r in act))
    write_new(output / "requests-reason-all.jsonl", b"".join(_line(r) for r in reason))
    write_new(output / "requests-read-all.jsonl", b"".join(_line(r) for r in read))
    return settings


def _content(record: dict | None) -> str | None:
    if not record or record.get("status") != 200:
        return None
    try:
        content = record["body"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if type(content) is str else None


def _state(dialogue: dict, upto: int, readings: dict) -> list[tuple] | None:
    """Facts known before checkpoint ``upto``: assertions in order, retractions applied."""
    facts: list[tuple] = []
    for index, turn in enumerate(dialogue["turns"][:upto]):
        if turn["role"] != "user":
            continue
        for j in range(len(turn["lines"])):
            reading = readings.get(f"{dialogue['id']}#t{index:02d}l{j:02d}")
            if reading is None:
                return None
            if reading[0] == "not_owns":
                facts = [f for f in facts if f != ("owns", reading[1], reading[2])]
            elif reading[0] != "other":
                facts.append(reading)
    return facts


def hybrid_action(dialogue: dict, upto: int, readings: dict) -> dict | None:
    facts = _state(dialogue, upto, readings)
    if facts is None:
        return None
    result = answer_from_facts(facts, dialogue["names"], dialogue["id"])
    if result["route"] == "ANSWER":
        return {"action": "answer", "name": result["answer"]}
    if result["route"] == "CLARIFY":
        return {"action": "ask_which"}
    if result["route"] == "MISSING_NAME":
        return {"action": "ask_name", "about": result["detail"][0]}
    return {"action": "ask_restate", "route": result["route"]}


def judge_action(expect: dict, got: dict | None) -> str:
    if got is None:
        return "failed"
    if got == expect or (got.get("action") == expect["action"] == "ask_which"):
        return "right"
    return "wrong_answer" if got.get("action") == "answer" else "wrong_ask"


def _point(dialogue: dict, index: int) -> str:
    kind = dialogue["kind"]
    if kind in ("missing", "choice"):
        later = any(t["role"] == "system" and t["expect"] for t in dialogue["turns"][:index])
        return f"{kind}-{'after' if later else 'ask'}"
    return kind


def judge(entry: dict) -> dict:
    """The plan's rule, against the strongest LLM-alone arm (most right actions, then fewest wrong answers)."""
    hybrid = entry["hybrid"]["all"]
    arms = [arm for arm in ALONE if arm in entry]
    best = max(arms, key=lambda arm: (Fraction(entry[arm]["all"]["right"], entry[arm]["all"]["checkpoints"]),
                                      -entry[arm]["all"]["wrong_answer"]))
    alone = entry[best]["all"]
    gain = Fraction(hybrid["right"], hybrid["checkpoints"]) - Fraction(alone["right"], alone["checkpoints"])
    passed = gain >= MIN_GAIN and 2 * hybrid["wrong_answer"] <= alone["wrong_answer"]
    return {"decision": "CONTINUE" if passed else "REVISIT", "compared_with": best,
            "gain_points": round(100 * float(gain), 1), "alone": alone, "hybrid": hybrid}


def _records(path: Path) -> dict | None:
    return {r["id"]: r for r in _read(path)} if path.exists() else None


def score(output: Path, result_name: str = "result.json") -> dict:
    output = Path(output).resolve()
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    dialogues = _read(output / "dialogues.jsonl")
    report = {"contract": CONTRACT, "set": settings["set"], "models": {}}
    for directory in sorted(p for p in (output / "responses").iterdir() if p.is_dir()):
        act = _records(directory / "act-all.jsonl")
        reason = _records(directory / "reason-all.jsonl")
        read = _records(directory / "read-all.jsonl")
        readings = {rid: parse_reading(_content(record)) for rid, record in (read or {}).items()}
        arms = [arm for arm, replies in zip(ARMS, (act, reason, read)) if replies is not None]
        rows, lines = [], Counter()
        for dialogue in dialogues:
            labels, names = inventory(dialogue)
            for index, turn in enumerate(dialogue["turns"]):
                if turn["role"] == "user":
                    for j, truth in enumerate(turn["facts"]):
                        got = readings.get(f"{dialogue['id']}#t{index:02d}l{j:02d}")
                        key = "reply" if turn["context"] else truth[0]
                        lines[(key, "lines")] += 1
                        lines[(key, "right")] += got == tuple(truth)
                if turn["role"] == "system" and turn["expect"] is not None:
                    cid = f"{dialogue['id']}#c{index:02d}"
                    got = {"alone": parse_action(_content((act or {}).get(cid))),
                           "alone_reasoned": parse_reasoned_action(_content((reason or {}).get(cid))),
                           "hybrid": hybrid_action(dialogue, index, readings) if read else None}
                    row = {"dialogue": dialogue["id"], "point": _point(dialogue, index), "expect": turn["expect"]}
                    for arm in arms:
                        row[arm] = got[arm]
                        row[f"{arm}_outcome"] = judge_action(turn["expect"], got[arm])
                    rows.append(row)
        entry = {}
        for arm in arms:
            for point in ["all"] + sorted({r["point"] for r in rows}):
                selected = [r for r in rows if point in ("all", r["point"])]
                counts = Counter(r[f"{arm}_outcome"] for r in selected)
                entry.setdefault(arm, {})[point] = {"checkpoints": len(selected),
                                                    **{k: counts[k] for k in ("right", "wrong_answer", "wrong_ask", "failed")}}
        entry["lines"] = {f"{k}:{m}": v for (k, m), v in sorted(lines.items())}
        entry["rows"] = rows
        if settings["set"] == "eval" and "hybrid" in entry and any(arm in entry for arm in ALONE):
            entry["judgement"] = judge(entry)
        report["models"][directory.name] = entry
    write_new(output / result_name, (json.dumps(report, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return report


__all__ = ["ALONE", "ARMS", "CONTRACT", "SETS", "hybrid_action", "inventory", "judge", "judge_action", "prepare", "score"]
