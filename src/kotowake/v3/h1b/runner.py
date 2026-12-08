"""H1-B stages that run in WSL2: prepare questions and requests, score stored replies.

``prepare`` and ``prepare_dev`` never contact a model; ``score`` reads only
replies already stored by ``scripts/h1_transport.ps1``. Nothing here changes
what a model said, and no sealed R2 split is read.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil

from ..h1 import runner as h1_runner
from ..h1.prompts import SYSTEM as H1_SYSTEM, inventory, sentence_lines
from ..research_data.generate import structures
from ..research_data.seal import write_new
from ..r3j.worlds import holdout_structures, random_query_rows
from .general import combine, question_text
from .surfaces import RENDERERS
from .views import (V2_RECHECK, V2_SYSTEM, plain_text, swapped, v1_reading, v2_body, v2_options,
                    v2_reading)


CONTRACT = "h1b-rewrite-check.1"
NAMES = ("サキ", "トワ")
EVAL = {"seed": 20261208, "worlds": 100, "surfaces": ("S1", "S2")}
SENT = ("direct", "reasoned", "hybrid_sentence", "view2")
ARMS = ("direct", "reasoned", "sentence", "checked", "sentence_h1rules")
MIN_ERRORS = 4
MAX_IDEAL_LOSS = 6
SOURCES = ("src/kotowake/v3/h1b/surfaces.py", "src/kotowake/v3/h1b/views.py",
           "src/kotowake/v3/h1b/general.py", "src/kotowake/v3/h1b/runner.py",
           "src/kotowake/v3/h1/prompts.py", "src/kotowake/v3/h1/runner.py",
           "src/kotowake/v3/h1/core.py", "src/kotowake/v3/h1/surfaces.py",
           "src/kotowake/v3/r3j/worlds.py", "src/kotowake/v3/r3g/route.py",
           "src/kotowake/v3/research_data/generate.py",
           "src/kotowake/v3/research_data/world_reference.py", "scripts/h1_transport.ps1",
           "scripts/h1b_run.py", "docs/v3/tasks/H1-B-rewrite-verification.md")


def _line(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_questions(seed: int, worlds: int, surfaces=EVAL["surfaces"]) -> tuple[list[dict], list[dict]]:
    """Fresh worlds, each asked in every surface, with the fact each line states."""
    available = tuple(structures()[:40]) + tuple(holdout_structures())
    rows = random_query_rows(available, NAMES, 2, seed, "h1b")
    random.Random(seed).shuffle(rows)
    if worlds > len(rows):
        raise ValueError("more worlds requested than generated")
    questions, gold = [], []
    for index, row in enumerate(rows[:worlds]):
        for surface in surfaces:
            lines = RENDERERS[surface](row["world"], row["query"], random.Random(f"{seed}:{index}:{surface}"))
            text = "\n".join(line for line, _ in lines)
            if sentence_lines(text) != [line for line, _ in lines]:
                raise ValueError("a rendered line is empty or contains a line break")
            identifier = f"{index:03d}-{surface}"
            questions.append({"id": identifier, "surface": surface, "text": text})
            gold.append({"id": identifier, "surface": surface, "world": row["world"], "query": row["query"],
                         "names": row["gold"]["names"], "line_facts": [list(fact) for _, fact in lines]})
    return questions, gold


def v2_requests(question: dict, version: str) -> list[dict]:
    labels, names = inventory(question["text"])
    return [{"id": f"{question['id']}#{index:02d}",
             "payload": v2_body(line, v2_options(line, labels, names), version)}
            for index, line in enumerate(sentence_lines(question["text"]))]


def _settings(root: Path, extra: dict) -> bytes:
    settings = {"contract": CONTRACT, "names": list(NAMES), "v2_system": V2_SYSTEM,
                "v1_system": H1_SYSTEM["hybrid_sentence"], "r2_splits_read": [],
                "source_sha256": {relative: _sha(root / relative) for relative in SOURCES
                                  if (root / relative).exists()}, **extra}
    return (json.dumps(settings, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


def prepare(root: Path, output: Path, version: str) -> dict:
    """The evaluation set: questions, gold and request files for every condition."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if version not in V2_SYSTEM:
        raise ValueError("unknown V2 version")
    questions, gold = build_questions(EVAL["seed"], EVAL["worlds"], EVAL["surfaces"])
    files, counts = {}, Counter()
    for surface in EVAL["surfaces"]:
        selected = [q for q in questions if q["surface"] == surface]
        for condition in SENT:
            lines = [line for q in selected for line in (
                v2_requests(q, version) if condition == "view2" else h1_runner.requests_for(condition, q))]
            files[f"requests-{condition}-{surface}.jsonl"] = b"".join(_line(line) for line in lines)
            counts[condition] += len(lines)
    settings = _settings(root, {"set": "eval", **EVAL, "surfaces": list(EVAL["surfaces"]),
                                "view2_version": version, "questions": len(questions),
                                "requests": dict(counts)})
    write_new(output / "settings.json", settings)
    write_new(output / "questions.jsonl", b"".join(_line(q) for q in questions))
    write_new(output / "gold.jsonl", b"".join(_line(g) for g in gold))
    for name, data in files.items():
        write_new(output / name, data)
    return json.loads(settings)


def prepare_dev(root: Path, output: Path, source: Path, version: str,
                reuse_view2: Path | None = None) -> dict:
    """Development set: an earlier run's questions and stored replies, plus V2 requests.

    The earlier run (H1 run-1) has already served as an evaluation; here it is used
    only to choose the V2 wording. Its files are copied, not changed. ``reuse_view2``
    names another development run whose V2 replies are copied too, allowed only when
    its V2 request files are byte-identical to the ones written here.
    """
    root, output, source = Path(root).resolve(), Path(output).resolve(), Path(source).resolve()
    if version not in V2_SYSTEM:
        raise ValueError("unknown V2 version")
    questions = _read(source / "questions.jsonl")
    surfaces = sorted({q["surface"] for q in questions})
    copied = {}
    output.mkdir(parents=True, exist_ok=False)
    for name in ("questions.jsonl", "gold.jsonl"):
        shutil.copyfile(source / name, output / name)
        copied[name] = _sha(source / name)
    for directory in sorted(p for p in (source / "responses").iterdir() if p.is_dir()):
        (output / "responses" / directory.name).mkdir(parents=True)
        for condition in ("direct", "reasoned", "hybrid_sentence"):
            for surface in surfaces:
                name = f"{condition}-{surface}.jsonl"
                if (directory / name).exists():
                    shutil.copyfile(directory / name, output / "responses" / directory.name / name)
                    copied[f"responses/{directory.name}/{name}"] = _sha(directory / name)
    counts = Counter()
    for surface in surfaces:
        lines = [line for q in questions if q["surface"] == surface for line in v2_requests(q, version)]
        write_new(output / f"requests-view2-{surface}.jsonl", b"".join(_line(line) for line in lines))
        counts["view2"] += len(lines)
    if reuse_view2 is not None:
        reuse_view2 = Path(reuse_view2).resolve()
        for surface in surfaces:
            name = f"requests-view2-{surface}.jsonl"
            if (reuse_view2 / name).read_bytes() != (output / name).read_bytes():
                raise ValueError("V2 requests differ; replies cannot be reused")
        for directory in sorted(p for p in (reuse_view2 / "responses").iterdir() if p.is_dir()):
            for surface in surfaces:
                name = f"view2-{surface}.jsonl"
                if (directory / name).exists():
                    (output / "responses" / directory.name).mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(directory / name, output / "responses" / directory.name / name)
                    copied[f"reused:{directory.name}/{name}"] = _sha(directory / name)
    settings = _settings(root, {"set": "dev", "surfaces": surfaces, "view2_version": version,
                                "view2_reused_from": None if reuse_view2 is None else (
                                    str(reuse_view2.relative_to(root)) if reuse_view2.is_relative_to(root)
                                    else str(reuse_view2)),
                                "copied_from": str(source.relative_to(root)) if source.is_relative_to(root)
                                else str(source),
                                "copied_sha256": copied, "questions": len(questions),
                                "requests": dict(counts)})
    write_new(output / "settings.json", settings)
    return json.loads(settings)


def _first_pass(output: Path, model: str, questions: dict, surfaces) -> tuple[dict, dict]:
    v1, v2 = {}, {}
    for surface in surfaces:
        for condition, table in (("hybrid_sentence", v1), ("view2", v2)):
            path = output / "responses" / model / f"{condition}-{surface}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"{path.name} is not stored yet")
            for record in _read(path):
                table[record["id"]] = record
    return v1, v2


def prepare_recheck(output: Path, model: str) -> dict:
    """Second V2 pass, reversed option order, for lines where V2 disagreed with V1.

    Which lines are asked again depends only on the model's own two readings,
    never on gold: a running system could do the same.
    """
    output = Path(output).resolve()
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    version = settings["view2_version"]
    if not V2_RECHECK[version]:
        raise ValueError(f"V2 version {version} has no recheck")
    questions = {q["id"]: q for q in _read(output / "questions.jsonl")}
    v1, v2 = _first_pass(output, model, questions, settings["surfaces"])
    files, count = {}, 0
    for surface in settings["surfaces"]:
        lines_out = []
        for qid, question in questions.items():
            if question["surface"] != surface:
                continue
            labels, names = inventory(question["text"])
            for index, line in enumerate(sentence_lines(question["text"])):
                rid = f"{qid}#{index:02d}"
                keys = v2_options(line, labels, names)
                first, second = v1_reading(v1[rid]), v2_reading(v2[rid], keys)
                if first is not None and second is not None and first != second:
                    lines_out.append({"id": rid, "payload": v2_body(line, swapped(keys), version)})
        files[f"requests-view2r-{surface}.jsonl"] = b"".join(_line(line) for line in lines_out)
        count += len(lines_out)
    manifest = {"model": model, "view2_version": version, "lines": count,
                "first_pass_sha256": {f"{c}-{s}.jsonl": _sha(output / "responses" / model / f"{c}-{s}.jsonl")
                                      for c in ("hybrid_sentence", "view2") for s in settings["surfaces"]}}
    for name, data in files.items():
        write_new(output / name, data)
    write_new(output / "recheck.json",
              (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    return manifest


def outcome(gold_names, prediction: dict) -> str:
    """ideal / wrong / asked / failed. Every flag counts as asking."""
    route = prediction["route"]
    if route == "FAILED":
        return "failed"
    if route == "ANSWER":
        return "ideal" if len(gold_names) == 1 and prediction["answer"] == gold_names[0] else "wrong"
    if route == "CLARIFY":
        return "ideal" if len(gold_names) > 1 else "asked"
    return "asked"


def _alone(condition: str, record: dict | None, question: dict) -> dict:
    if record is None:
        return {"route": "FAILED", "answer": None, "reason": "missing reply"}
    result = h1_runner.interpret(condition, [record], question)
    if result["route"] == "INCOMPLETE":
        return {"route": "FAILED", "answer": None, "reason": result.get("reason")}
    return result


def _h1_rules(records: list[dict], question: dict, gold: dict) -> dict:
    result = h1_runner.interpret("hybrid_sentence", records, question, gold)
    if result["route"] == "INCOMPLETE":
        reason = result.get("reason") or ""
        return {"route": "H1_INVALID" if reason.startswith("invalid meaning") else "FAILED",
                "answer": None, "reason": reason}
    return {"route": result["route"], "answer": result.get("answer")}


def _cost(records: list[dict]) -> dict:
    seconds = [r["seconds"] for r in records if type(r.get("seconds")) in (int, float)]
    usage = [(r.get("body") or {}).get("usage") or {} for r in records if type(r.get("body")) is dict]
    return {"calls": len(records), "seconds": round(sum(seconds), 3),
            "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
            "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage)}


def _summary(gold: list[dict], outcomes: dict) -> dict:
    total = Counter(outcomes[g["id"]] for g in gold)
    by_surface, by_depth = {}, {}
    for g in gold:
        hit = outcomes[g["id"]] == "ideal"
        for table, key in ((by_surface, g["surface"]), (by_depth, str(g["query"]["hops"]))):
            cell = table.setdefault(key, [0, 0])
            cell[0] += hit
            cell[1] += 1
    return {"rows": len(gold), **{key: total[key] for key in ("ideal", "wrong", "asked", "failed")},
            "wrong_when_asking_was_due": sum(outcomes[g["id"]] == "wrong" and len(g["names"]) > 1 for g in gold),
            "ideal_by_surface": dict(sorted(by_surface.items())),
            "ideal_by_depth": dict(sorted(by_depth.items()))}


def _line_table(entries) -> dict:
    """Per-line agreement of V1 and V2 with the rendered fact (evaluation set only).

    ``v2`` is V2's first answer; ``kept`` is what the checked arm keeps for the line
    after the recheck (one reading, or V1's and V2's when they still disagree).
    """
    table = {}
    for surface, kind, v1, v2, kept, truth in entries:
        for key in (f"{surface}:all", f"{surface}:{kind}"):
            cell = table.setdefault(key, Counter())
            cell["lines"] += 1
            cell["v1_right"] += v1 == truth
            cell["v2_right"] += v2 == truth
            cell["disagree"] += v1 != v2
            cell["kept_two"] += len(kept) > 1
            cell["caught"] += v1 != truth and len(kept) > 1 and truth in kept
            cell["false_alarm"] += v1 == truth and len(kept) > 1
            cell["withdrawn_by_recheck"] += v1 != v2 and v1 is not None and v2 is not None and len(kept) == 1
            cell["both_wrong_same"] += v1 != truth and v1 == v2
            cell["v1_wrong_not_flagged"] += v1 != truth and len(kept) == 1
    return {key: dict(value) for key, value in sorted(table.items())}


def judge(entry: dict) -> dict:
    """The rule fixed in the plan (§6), applied to one model's evaluation results."""
    sentence, checked = entry["sentence"], entry["checked"]
    facts = {"sentence_wrong": sentence["wrong"], "checked_wrong": checked["wrong"],
             "sentence_ideal": sentence["ideal"], "checked_ideal": checked["ideal"],
             "allowed_wrong": sentence["wrong"] // 2, "allowed_ideal_floor": sentence["ideal"] - MAX_IDEAL_LOSS}
    if sentence["wrong"] < MIN_ERRORS:
        decision = "UNDETERMINED_TOO_FEW_ERRORS"
    elif checked["wrong"] <= facts["allowed_wrong"] and checked["ideal"] >= facts["allowed_ideal_floor"]:
        decision = "CONTINUE"
    else:
        decision = "REVISIT"
    return {"decision": decision, **facts}


def score(output: Path, result_name: str = "result.json") -> dict:
    """Score every model directory whose replies are all stored."""
    output = Path(output).resolve()
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    version = settings["view2_version"]
    questions = {q["id"]: q for q in _read(output / "questions.jsonl")}
    gold = _read(output / "gold.jsonl")
    gold_by_id = {g["id"]: g for g in gold}
    lines = {qid: sentence_lines(q["text"]) for qid, q in questions.items()}
    expected = {"direct": list(questions), "reasoned": list(questions),
                "hybrid_sentence": [f"{qid}#{i:02d}" for qid in questions for i in range(len(lines[qid]))]}
    expected["view2"] = expected["hybrid_sentence"]
    recheck = V2_RECHECK[version]
    conditions = SENT
    if recheck:
        conditions = SENT + ("view2r",)
        expected["view2r"] = [record["id"] for surface in settings["surfaces"]
                              for record in (_read(output / f"requests-view2r-{surface}.jsonl")
                                             if (output / f"requests-view2r-{surface}.jsonl").exists() else [])]
    report = {"contract": CONTRACT, "set": settings["set"], "view2_version": version, "models": {},
              "missing": {}}
    if recheck and not (output / "recheck.json").exists():
        report["missing"]["*"] = ["view2r: recheck not prepared"]
    directories = sorted(p for p in (output / "responses").iterdir() if p.is_dir()) \
        if (output / "responses").exists() else []
    for directory in directories:
        if report["missing"].get("*"):
            break
        records, missing = {}, []
        for condition in conditions:
            stored = {}
            for surface in settings["surfaces"]:
                path = directory / f"{condition}-{surface}.jsonl"
                for record in (_read(path) if path.exists() else []):
                    stored[record["id"]] = record
            if set(stored) != set(expected[condition]):
                missing.append(f"{condition}: {len(set(stored) & set(expected[condition]))}/{len(expected[condition])}")
            records[condition] = stored
        if missing:
            report["missing"][directory.name] = missing
            continue
        predictions = {arm: {} for arm in ARMS}
        line_entries, examples, readings_log = [], [], {}
        recheck_counts = Counter()
        for qid, question in questions.items():
            g = gold_by_id[qid]
            labels, names = inventory(question["text"])
            ids = [f"{qid}#{i:02d}" for i in range(len(lines[qid]))]
            v1 = [v1_reading(records["hybrid_sentence"][i]) for i in ids]
            v2 = [v2_reading(records["view2"][i], v2_options(line, labels, names))
                  for i, line in zip(ids, lines[qid])]
            for condition in ("direct", "reasoned"):
                predictions[condition][qid] = _alone(condition, records[condition].get(qid), question)
            predictions["sentence_h1rules"][qid] = _h1_rules([records["hybrid_sentence"][i] for i in ids],
                                                             question, g)
            if any(reading is None for reading in v1):
                predictions["sentence"][qid] = {"route": "FAILED", "answer": None, "reason": "V1 reply unusable"}
            else:
                predictions["sentence"][qid] = combine([(reading,) for reading in v1], names, qid)
            final_v2 = list(v2)
            if recheck:
                for index, (a, b) in enumerate(zip(v1, v2)):
                    if a is not None and b is not None and a != b:
                        keys = swapped(v2_options(lines[qid][index], labels, names))
                        again = v2_reading(records["view2r"][ids[index]], keys)
                        final_v2[index] = b if again == b else None
                        recheck_counts["rechecked"] += 1
                        recheck_counts["confirmed" if again == b else "withdrawn"] += 1
            kept = []
            for a, b in zip(v1, final_v2):
                kept.append(tuple(r for r in dict.fromkeys((a, b)) if r is not None))
            if any(not readings for readings in kept):
                predictions["checked"][qid] = {"route": "FAILED", "answer": None, "reason": "no usable reading"}
            else:
                predictions["checked"][qid] = combine(kept, names, qid)
            readings_log[qid] = {"v1": [list(r) if r else None for r in v1],
                                 "v2": [list(r) if r else None for r in v2],
                                 "v2_after_recheck": [list(r) if r else None for r in final_v2]}
            if "line_facts" in g:
                for line_index, truth in enumerate(g["line_facts"]):
                    line_entries.append((question["surface"], truth[0], v1[line_index], v2[line_index],
                                         kept[line_index], tuple(truth)))
            checked = predictions["checked"][qid]
            if checked["route"] == "CLARIFY" and checked.get("reason") == "reading":
                examples.append({
                    "id": qid, "surface": question["surface"],
                    "sentence_outcome": outcome(g["names"], predictions["sentence"][qid]),
                    "gold_names": g["names"],
                    "lines": [{"text": lines[qid][i], "v1": plain_text(v1[i]) if v1[i] else None,
                               "v2": plain_text(v2[i]) if v2[i] else None,
                               "v2_after_recheck": plain_text(final_v2[i]) if final_v2[i] else None,
                               "truth": plain_text(tuple(g["line_facts"][i])) if "line_facts" in g else None}
                              for i in checked["deciding_lines"]],
                    "question_to_user": question_text(checked, lines[qid], kept)})
        outcomes = {arm: {qid: outcome(gold_by_id[qid]["names"], p) for qid, p in table.items()}
                    for arm, table in predictions.items()}
        entry = {arm: _summary(gold, outcomes[arm]) for arm in ARMS}
        entry["direct"]["cost"] = _cost(list(records["direct"].values()))
        entry["reasoned"]["cost"] = _cost(list(records["reasoned"].values()))
        entry["sentence"]["cost"] = _cost(list(records["hybrid_sentence"].values()))
        entry["checked"]["cost"] = _cost(list(records["hybrid_sentence"].values()) + list(records["view2"].values())
                                         + list(records.get("view2r", {}).values()))
        entry["recheck"] = dict(recheck_counts) if recheck else None
        for arm in ARMS:
            entry[arm]["routes"] = dict(Counter(p["route"] for p in predictions[arm].values()))
        paired = Counter((outcomes["sentence"][qid], outcomes["checked"][qid]) for qid in questions)
        entry["sentence_to_checked"] = {f"{a}->{b}": n for (a, b), n in sorted(paired.items())}
        entry["checked_open_questions"] = sum(bool(p.get("open_lines")) for p in predictions["checked"].values())
        entry["checked_open_lines"] = sum(len(p.get("open_lines", ())) for p in predictions["checked"].values())
        entry["lines"] = _line_table(line_entries) if line_entries else None
        examples.sort(key=lambda e: (e["sentence_outcome"] != "wrong", e["surface"], e["id"]))
        entry["clarification_examples"] = examples
        entry["per_question"] = {qid: {arm: {"route": predictions[arm][qid]["route"],
                                             "answer": predictions[arm][qid].get("answer"),
                                             "outcome": outcomes[arm][qid]} for arm in ARMS}
                                 for qid in questions}
        entry["readings"] = readings_log
        if settings["set"] == "eval":
            entry["judgement"] = judge(entry)
            s2 = {arm: entry[arm]["ideal_by_surface"].get("S2", [0, 0])[0] for arm in ARMS}
            best = max(("direct", "reasoned"), key=lambda arm: s2[arm])
            entry["s2_alone_vs_checked"] = {"best_alone": best, "alone_ideal": s2[best],
                                            "checked_ideal": s2["checked"],
                                            "rows": entry["checked"]["ideal_by_surface"].get("S2", [0, 0])[1]}
        report["models"][directory.name] = entry
    write_new(output / result_name,
              (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    return report


__all__ = ["ARMS", "CONTRACT", "EVAL", "NAMES", "SENT", "build_questions", "judge", "outcome",
           "prepare", "prepare_dev", "score", "v2_requests"]
