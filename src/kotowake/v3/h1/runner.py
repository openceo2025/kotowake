"""H1 stages that run in WSL2: prepare the questions and requests, score replies.

``prepare`` never contacts a model. ``score`` reads only replies already stored
by the transport, so nothing here can change what a model said.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from ..research_data.generate import structures
from ..research_data.seal import write_new
from ..r3j.worlds import holdout_structures, random_query_rows
from .core import InvalidMeaning, assemble, core_answer, meaning_to_world
from .prompts import (CONDITIONS, MAX_TOKENS, SYSTEM, inventory, request_body, sentence_bodies)
from .surfaces import NAME_TEMPLATES, OWNERSHIP_TEMPLATES, render_s1


CONTRACT = "h1-alone-vs-hybrid.1"
NAMES = ("ナツ", "フユ")
SURFACES = ("S0", "S1")
# 100 worlds, each in two wordings. The plan first said 200; the development run measured
# 11-28 s per call, and the per-line condition needs about 16 calls per question.
SETS = {"eval": {"seed": 20261117, "worlds": 100}, "dev": {"seed": 20261118, "worlds": 10}}
ALONE = ("direct", "reasoned")
HYBRIDS = ("hybrid", "hybrid_sentence")
_OBJECT = re.compile(r"\{[^{}]*\}")
SOURCES = ("src/kotowake/v3/h1/prompts.py", "src/kotowake/v3/h1/surfaces.py",
           "src/kotowake/v3/h1/core.py", "src/kotowake/v3/h1/runner.py",
           "src/kotowake/v3/r3j/worlds.py", "src/kotowake/v3/r3g/route.py",
           "src/kotowake/v3/research_data/generate.py",
           "src/kotowake/v3/research_data/world_reference.py", "scripts/h1_transport.ps1")


def _line(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def build_questions(seed: int, worlds: int) -> tuple[list[dict], list[dict]]:
    """Fresh worlds, each asked in both surfaces. Nothing is trained on them.

    Structures come from generator code: the 40 training families and the 67
    R3-J families. The dev_tune and dev_eval families are left out.
    """
    available = tuple(structures()[:40]) + tuple(holdout_structures())
    rows = random_query_rows(available, NAMES, 2, seed, "h1")
    random.Random(seed).shuffle(rows)
    if worlds > len(rows):
        raise ValueError("more worlds requested than generated")
    questions, gold = [], []
    for index, row in enumerate(rows[:worlds]):
        reworded = render_s1(row["world"], row["query"], random.Random(f"{seed}:{index}"))
        for surface, text in (("S0", row["text"]), ("S1", reworded)):
            identifier = f"{index:03d}-{surface}"
            questions.append({"id": identifier, "surface": surface, "text": text})
            gold.append({"id": identifier, "surface": surface, "world": row["world"],
                         "query": row["query"], "names": row["gold"]["names"]})
    return questions, gold


def requests_for(condition: str, question: dict) -> list[dict]:
    """Request lines for one question: one, or one per line for ``hybrid_sentence``."""
    if condition == "hybrid_sentence":
        return [{"id": f"{question['id']}#{index:02d}", "payload": body}
                for index, body in enumerate(sentence_bodies(question["text"]))]
    return [{"id": question["id"], "payload": request_body(condition, question["text"])}]


def prepare(root: Path, output: Path, which: str = "eval", primary_hybrid: str | None = None) -> dict:
    """Write questions, gold and one request file per condition and surface.

    ``primary_hybrid`` names the hybrid condition the plan's judgement uses. It is
    chosen on the development questions and fixed here, before any evaluation reply.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    if primary_hybrid is not None and primary_hybrid not in HYBRIDS:
        raise ValueError("primary_hybrid must name a hybrid condition")
    questions, gold = build_questions(**SETS[which])
    settings = {
        "contract": CONTRACT, "set": which, **SETS[which], "names": list(NAMES),
        "conditions": list(CONDITIONS), "surfaces": list(SURFACES), "primary_hybrid": primary_hybrid,
        "system_prompts": SYSTEM, "max_tokens": MAX_TOKENS,
        "s1_templates": {"name": list(NAME_TEMPLATES), "ownership": list(OWNERSHIP_TEMPLATES)},
        "questions": len(questions), "requests": {},
        "source_sha256": {relative: sha256((root / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for relative in SOURCES if (root / relative).exists()},
        "r2_splits_read": [],
    }
    files = {}
    for condition in CONDITIONS:
        count = 0
        for surface in SURFACES:
            # The transport cuts "id" and "payload" out textually; keep this exact shape.
            lines = [line for q in questions if q["surface"] == surface
                     for line in requests_for(condition, q)]
            files[f"requests-{condition}-{surface}.jsonl"] = b"".join(_line(line) for line in lines)
            count += len(lines)
        settings["requests"][condition] = count
    write_new(output / "settings.json",
              (json.dumps(settings, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    write_new(output / "questions.jsonl", b"".join(_line(q) for q in questions))
    write_new(output / "gold.jsonl", b"".join(_line(g) for g in gold))
    for name, data in files.items():
        write_new(output / name, data)
    return settings


def _content(record: dict) -> str | None:
    if record.get("status") != 200:
        return None
    try:
        content = record["body"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if type(content) is str else None


def _json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _action(value) -> dict:
    if type(value) is not dict or value.get("action") not in ("answer", "clarify"):
        return {"route": "INCOMPLETE", "answer": None, "reason": "no action"}
    if value["action"] == "clarify":
        return {"route": "CLARIFY", "answer": None}
    if type(value.get("name")) is not str:
        return {"route": "INCOMPLETE", "answer": None, "reason": "answer without a name"}
    return {"route": "ANSWER", "answer": value["name"]}


def _meaning_report(meaning, gold) -> dict:
    """Compare the rewritten meaning with the gold world by label (scoring only)."""
    label_of = {entity["id"]: entity["label"] for entity in gold["world"]["entities"]}
    names = {entity["label"]: entity["name"] for entity in gold["world"]["entities"]}
    edges = {(label_of[a], label_of[b]) for a, b in gold["world"]["edges"]}
    query = gold["query"]
    try:
        said_names = {item["label"]: item["name"] for item in meaning["names"]}
        said_edges = {(item["owner"], item["owned"]) for item in meaning["owns"]}
        report = {
            "names_right": sum(said_names.get(label) == name for label, name in names.items()),
            "edges_exact": said_edges == edges,
            "edges_reversed": sum((b, a) in said_edges and (a, b) not in said_edges for a, b in edges),
            "edges_missing": len(edges - said_edges),
            "edges_extra": len(said_edges - edges),
            "anchor": meaning["anchor"] == label_of[query["anchor"]],
            "hops": meaning["hops"] == query["hops"],
            "focus": meaning["focus"] == (None if query["focus"] is None else label_of[query["focus"]]),
        }
    except (KeyError, TypeError):
        return {"parsed": False}
    report["parsed"] = True
    report["exact"] = (report["names_right"] == 6 and report["edges_exact"] and report["anchor"]
                       and report["hops"] and report["focus"])
    return report


def _through_core(meaning, question: dict, gold: dict | None) -> dict:
    labels, names = inventory(question["text"])
    result = {"meaning": _meaning_report(meaning, gold) if gold is not None else None}
    try:
        world, query = meaning_to_world(labels, names, meaning)
        result.update(core_answer(world, query, question["id"]))
    except InvalidMeaning as error:
        result.update(route="INCOMPLETE", answer=None, reason=f"invalid meaning: {error}")
    return result


def interpret(condition: str, records: list[dict], question: dict, gold: dict | None = None) -> dict:
    """Turn the stored replies for one question into ANSWER / CLARIFY / INCOMPLETE.

    No retries and no repair. ``records`` holds one reply, or one per line in order.
    """
    contents = [_content(record) for record in records]
    if any(content is None for content in contents):
        bad = next(r for r, c in zip(records, contents) if c is None)
        return {"route": "INCOMPLETE", "answer": None, "reason": f"no content (http {bad.get('status')})"}
    if condition == "hybrid_sentence":
        values = [_json(content.strip()) for content in contents]
        if any(value is None for value in values):
            return {"route": "INCOMPLETE", "answer": None, "reason": "invalid JSON"}
        try:
            meaning = assemble(values)
        except InvalidMeaning as error:
            return {"route": "INCOMPLETE", "answer": None, "meaning": {"parsed": False},
                    "reason": f"invalid meaning: {error}"}
        return _through_core(meaning, question, gold)
    content = contents[0]
    if condition == "reasoned":
        tail = content.rsplit("最終回答", 1)[-1]
        found = _OBJECT.findall(tail) or _OBJECT.findall(content)
        if not found:
            return {"route": "INCOMPLETE", "answer": None, "reason": "no final JSON"}
        content = found[-1]
    value = _json(content.strip())
    if value is None:
        return {"route": "INCOMPLETE", "answer": None, "reason": "invalid JSON"}
    return _through_core(value, question, gold) if condition == "hybrid" else _action(value)


def _outcome(names, prediction) -> str:
    """ideal / wrong / unnecessary / incomplete. Answering when asking was due counts as wrong."""
    if prediction["route"] == "INCOMPLETE":
        return "incomplete"
    if prediction["route"] == "ANSWER":
        return "ideal" if len(names) == 1 and prediction["answer"] == names[0] else "wrong"
    return "ideal" if len(names) > 1 else "unnecessary"


def _summary(gold: list[dict], predictions: dict) -> dict:
    outcomes = {g["id"]: _outcome(g["names"], predictions[g["id"]]) for g in gold}
    total = Counter(outcomes.values())
    by_surface, by_depth = {}, {}
    for g in gold:
        hit = outcomes[g["id"]] == "ideal"
        for table, key in ((by_surface, g["surface"]), (by_depth, str(g["query"]["hops"]))):
            cell = table.setdefault(key, [0, 0])
            cell[0] += hit
            cell[1] += 1
    return {"rows": len(gold), "ideal": total["ideal"], "wrong": total["wrong"],
            "unnecessary_clarification": total["unnecessary"], "incomplete": total["incomplete"],
            "missed_clarification": sum(outcomes[g["id"]] == "wrong" and len(g["names"]) > 1 for g in gold),
            "answerable_rows": sum(len(g["names"]) == 1 for g in gold),
            "ideal_by_surface": dict(sorted(by_surface.items())),
            "ideal_by_depth": dict(sorted(by_depth.items())), "outcomes": outcomes}


def _cost(records: list[dict], questions: int) -> dict:
    seconds = [r["seconds"] for r in records if type(r.get("seconds")) in (int, float)]
    bodies = [r["body"] for r in records if type(r.get("body")) is dict]
    usage = [body.get("usage") or {} for body in bodies]
    return {"calls": len(records), "seconds_total": sum(seconds),
            "seconds_per_question": sum(seconds) / questions if questions else None,
            "seconds_max_call": max(seconds) if seconds else None,
            "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
            "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
            "truncated": sum(bool(body.get("choices")) and body["choices"][0].get("finish_reason") == "length"
                             for body in bodies)}


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge(models: dict, primary_hybrid: str) -> dict:
    """The rule fixed in the plan (§6). Cases it does not name are left undetermined."""
    facts = {}
    for model, entry in models.items():
        hybrid = entry[primary_hybrid]
        rows = hybrid["rows"]
        alone = max(ALONE, key=lambda c: entry[c]["ideal"])
        ids = list(hybrid["outcomes"])
        hybrid_only = sum(hybrid["outcomes"][i] == "ideal" and entry[alone]["outcomes"][i] != "ideal" for i in ids)
        alone_only = sum(hybrid["outcomes"][i] != "ideal" and entry[alone]["outcomes"][i] == "ideal" for i in ids)
        gain = 100 * (hybrid["ideal"] - entry[alone]["ideal"]) / rows
        facts[model] = {
            "best_alone": alone, "alone_ideal": entry[alone]["ideal"], "hybrid_ideal": hybrid["ideal"],
            "rows": rows, "gain_points": gain, "alone_wrong": entry[alone]["wrong"],
            "hybrid_wrong": hybrid["wrong"], "hybrid_only_ideal": hybrid_only,
            "alone_only_ideal": alone_only, "alone_at_ceiling": entry[alone]["ideal"] >= .9 * rows,
            "continue": (gain >= 10 and 2 * hybrid["wrong"] <= entry[alone]["wrong"]
                         and hybrid_only > alone_only),
        }
    if any(fact["continue"] for fact in facts.values()):
        decision = "CONTINUE"
    elif any(fact["alone_at_ceiling"] for fact in facts.values()):
        decision = "RETEST_HARDER"
    elif all(fact["gain_points"] < 5 for fact in facts.values()):
        decision = "REVISIT"
    else:
        decision = "UNDETERMINED_BY_PLAN"
    return {"decision": decision, "primary_hybrid": primary_hybrid, "models": facts}


def score(output: Path, result_name: str = "result.json") -> dict:
    """Score every model directory. A condition counts only when all its replies are stored."""
    output = Path(output).resolve()
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in _read(output / "questions.jsonl")}
    gold = _read(output / "gold.jsonl")
    gold_by_id = {g["id"]: g for g in gold}
    expected = {condition: [record["id"] for surface in SURFACES
                            for record in _read(output / f"requests-{condition}-{surface}.jsonl")]
                for condition in CONDITIONS}
    oracle = {g["id"]: core_answer(g["world"], g["query"], g["id"]) for g in gold}
    report = {"contract": CONTRACT, "set": settings["set"],
              "oracle": {k: v for k, v in _summary(gold, oracle).items() if k != "outcomes"},
              "models": {}, "missing": {}}
    directories = sorted(p for p in (output / "responses").iterdir() if p.is_dir()) \
        if (output / "responses").exists() else []
    for directory in directories:
        entry, missing = {}, []
        for condition in CONDITIONS:
            records = []
            for surface in SURFACES:
                path = directory / f"{condition}-{surface}.jsonl"
                records += _read(path) if path.exists() else []
            by_id = {record["id"]: record for record in records}
            if set(by_id) != set(expected[condition]):
                missing.append(f"{condition}: {len(by_id)}/{len(expected[condition])}")
                continue
            grouped = {identifier: [] for identifier in questions}
            for identifier in expected[condition]:
                grouped[identifier.split("#")[0]].append(by_id[identifier])
            predictions = {i: interpret(condition, grouped[i], questions[i], gold_by_id[i]) for i in questions}
            entry[condition] = {**_summary(gold, predictions), "cost": _cost(records, len(questions)),
                                "incomplete_reasons": dict(Counter(
                                    p.get("reason", "") for p in predictions.values()
                                    if p["route"] == "INCOMPLETE"))}
            if condition in HYBRIDS:
                parsed = [p["meaning"] for p in predictions.values()
                          if p.get("meaning") and p["meaning"].get("parsed")]
                entry[condition]["meaning"] = {
                    "parsed": len(parsed), **{key: sum(r[key] for r in parsed) for key in (
                        "exact", "names_right", "edges_exact", "edges_reversed", "edges_missing",
                        "edges_extra", "anchor", "hops", "focus")}}
        if missing:
            report["missing"][directory.name] = missing
        report["models"][directory.name] = entry
    complete = {model: entry for model, entry in report["models"].items()
                if model not in report["missing"]}
    primary = settings.get("primary_hybrid")
    report["judgement"] = judge(complete, primary) if complete and primary else None
    for entry in report["models"].values():
        for summary in entry.values():
            summary.pop("outcomes")
    write_new(output / result_name,
              (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    return report


__all__ = ["CONTRACT", "HYBRIDS", "SETS", "build_questions", "interpret", "judge", "prepare",
           "requests_for", "score"]
