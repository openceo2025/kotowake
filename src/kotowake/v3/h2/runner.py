"""H2 stages that run in WSL2: choose problems, write requests, score stored replies.

Development uses JFLD validation (data/benchmarks/jfld/files). The public test
(data/benchmarks/jfld/external) can be prepared only with ``allow_test=True``
and only into a directory that does not exist yet: it is measured once.

Conditions: ``direct`` and ``reasoned`` (the LLM alone), ``vocab`` then ``read``
(the hybrid's two reading stages). The hybrid's answer comes from the solver.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from ...v2.fld.adapter import normalize_jfld_label, split_formula_facts
from ...v2.fld.formula import (Formula, FormulaAnd, FormulaAtom, FormulaImplies, FormulaNot, FormulaOr,
                               FormulaParseError, FormulaQuantifier, parse_formula)
from ..research_data.seal import write_new
from .reader import LABELS, PROMPTS, READER_VERSION, parse_vocab, problem_body, read_body, split_facts
from .checks import canonical, check_reading
from .framed import CONDITIONS as FRAME_STAGES, SURFACE, answer_framed, frame_requests, retry_requests
from .solver import Unsupported, decide
from .vocab import fill_predicates, normalize_vocab, text_mentions


CONTRACT = "h2-jfld-external.1"
CONFIGS = ("D1_minus", "D1", "D3", "D8")
SETS = {
    "dev": {"split": "validation", "seed": 20261208, "per_config": {"D1_minus": 10, "D1": 10, "D3": 20, "D8": 10}},
    # Development round 4: problems that no earlier step looked at (``exclude``).
    "check": {"split": "validation", "seed": 20261212, "per_config": {"D1_minus": 30, "D1": 30, "D3": 120, "D8": 40}},
    "test": {"split": "test", "seed": 20261209, "per_config": {"D1_minus": 60, "D1": 60, "D3": 120, "D8": 60}},
}
_OBJECT = re.compile(r"\{[^{}]*\}")


def _line(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _parquet(root: Path, split: str, config: str) -> Path:
    if split == "test":
        return root / "data/benchmarks/jfld/external" / config / "test-00000-of-00001.parquet"
    return root / "data/benchmarks/jfld/files" / config / f"{split}-00000-of-00001.parquet"


def select(root: Path, which: str, per_config=None, seed=None, exclude=None) -> tuple[list[dict], list[dict], dict]:
    import pyarrow.parquet as pq
    spec = SETS[which]
    per_config = per_config or spec["per_config"]
    seed = spec["seed"] if seed is None else seed
    questions, gold, files = [], [], {}
    for config in CONFIGS:
        count = per_config.get(config, 0)
        if not count:
            continue
        path = _parquet(root, spec["split"], config)
        files[f"{config}/{path.name}"] = _sha(path)
        table = pq.read_table(path, columns=["facts", "hypothesis", "facts_formula", "hypothesis_formula",
                                             "world_assump_label", "depth"])
        seen = set((exclude or {}).get(config, ()))
        pool = range(table.num_rows) if not seen else [i for i in range(table.num_rows) if i not in seen]
        indices = sorted(random.Random(f"{seed}:{config}").sample(pool, count))
        rows = table.take(indices).to_pylist()
        for index, row in zip(indices, rows):
            identifier = f"{config}-{index:05d}"
            questions.append({"id": identifier, "config": config, "facts": split_facts(row["facts"]),
                              "hypothesis": row["hypothesis"].strip()})
            gold.append({"id": identifier, "config": config, "label": normalize_jfld_label(row["world_assump_label"]),
                         "facts_formula": [text for _, text in split_formula_facts(row["facts_formula"])],
                         "hypothesis_formula": row["hypothesis_formula"], "depth": row["depth"]})
    return questions, gold, files


def prepare(root: Path, output: Path, which: str = "dev", allow_test: bool = False, per_config=None,
            version: int = READER_VERSION, exclude=None) -> dict:
    root, output = Path(root).resolve(), Path(output).resolve()
    if which == "test" and not allow_test:
        raise PermissionError("the JFLD test is measured once; pass allow_test explicitly")
    output.mkdir(parents=True, exist_ok=False)
    questions, gold, files = select(root, which, per_config, exclude=exclude)
    counts = Counter()
    for config in CONFIGS:
        selected = [q for q in questions if q["config"] == config]
        if not selected:
            continue
        for stage in (s for s in ("direct", "reasoned", "vocab") if s in PROMPTS[version]):
            lines = [{"id": q["id"], "payload": problem_body(stage, q["facts"], q["hypothesis"], version)} for q in selected]
            write_new(output / f"requests-{stage}-{config}.jsonl", b"".join(_line(line) for line in lines))
            counts[stage] += len(lines)
    settings = {"contract": CONTRACT, "set": which, **{k: v for k, v in SETS[which].items() if k != "per_config"},
                "per_config": per_config or SETS[which]["per_config"], "configs": sorted({q["config"] for q in questions},
                                                                                       key=CONFIGS.index),
                "source_sha256": files, "reader_version": version, "system_prompts": PROMPTS[version],
                "questions": len(questions),
                **({"excluded": {config: len(indices) for config, indices in exclude.items()}} if exclude else {}),
                "requests": dict(counts)}
    write_new(output / "settings.json", (json.dumps(settings, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    write_new(output / "questions.jsonl", b"".join(_line(q) for q in questions))
    write_new(output / "gold.jsonl", b"".join(_line(g) for g in gold))
    return settings


def _content(record: dict | None) -> str | None:
    if not record or record.get("status") != 200:
        return None
    try:
        content = record["body"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if type(content) is str else None


def _stored(output: Path, model: str, stage: str, configs) -> dict:
    records = {}
    for config in configs:
        path = output / "responses" / model / f"{stage}-{config}.jsonl"
        for record in (_read(path) if path.exists() else []):
            records[record["id"]] = record
    return records


def prepare_read(output: Path, model: str) -> dict:
    """Stage 2: one request per sentence, its grammar built from the stored vocabulary reply."""
    output = Path(output).resolve()
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    questions = _read(output / "questions.jsonl")
    vocab = _stored(output, model, "vocab", settings["configs"])
    if set(vocab) != {q["id"] for q in questions}:
        raise FileNotFoundError("not every vocabulary reply is stored")
    version = settings.get("reader_version", 1)
    counts, failed, cleaned = Counter(), [], []
    for config in settings["configs"]:
        lines = []
        for q in (q for q in questions if q["config"] == config):
            sentences = [sentence for _, sentence in q["facts"]] + [q["hypothesis"]]
            parsed = parse_vocab(_content(vocab[q["id"]]))
            if parsed is None and version < 3:
                failed.append(q["id"])
                continue
            predicates, constants = parsed or ([], [])
            if version >= 2:
                predicates, constants, log = normalize_vocab(predicates, constants)
                if version >= 3:
                    # The individuals are the 「その／この／あの」 descriptions as written; the
                    # predicate list is checked against the text (vocab.fill_predicates).
                    predicates, filled = fill_predicates(sentences, predicates)
                    mentions = text_mentions(sentences)
                    log += ([{"change": "vocabulary reply unusable"}] if parsed is None else []) + filled + [
                        {"change": "individuals from the text", "from": constants, "to": mentions}]
                    constants = mentions
                cleaned.append({"id": q["id"], "predicates": predicates, "constants": constants, "log": log})
                if not predicates:
                    failed.append(q["id"])
                    continue
            lines += [{"id": f"{q['id']}#{i:02d}", "payload": read_body(s, predicates, constants, version)}
                      for i, s in enumerate(sentences)]
        write_new(output / f"requests-read-{config}.jsonl", b"".join(_line(line) for line in lines))
        counts["read"] += len(lines)
    if cleaned:
        write_new(output / f"vocab-cleaned-{model}.jsonl", b"".join(_line(c) for c in cleaned))
    manifest = {"model": model, "reader_version": version, "requests": dict(counts), "vocabulary_unusable": failed,
                "vocab_sha256": {c: _sha(output / "responses" / model / f"vocab-{c}.jsonl") for c in settings["configs"]}}
    write_new(output / "read.json", (json.dumps(manifest, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return manifest


def prepare_frames(output: Path) -> dict:
    """Version 4, stage 1: one request per distinct sentence frame (no earlier reply is needed)."""
    output = Path(output).resolve()
    sentences, requests = frame_requests(_read(output / "questions.jsonl"))
    write_new(output / "frames.jsonl", b"".join(_line(s) for s in sentences))
    write_new(output / f"requests-frame-{SURFACE}.jsonl", b"".join(_line(r) for r in requests))
    return {"sentences": len(sentences), "without_llm": sum(s["request"] is None for s in sentences), "requests": len(requests)}


def prepare_retry(output: Path, model: str) -> dict:
    """Version 4, stage 2: ask again, sampled, where the first reply failed a check."""
    output = Path(output).resolve()
    first = {k: _content(r) for k, r in _stored(output, model, "frame", [SURFACE]).items()}
    requests, failed = retry_requests(_read(output / "questions.jsonl"), first)
    write_new(output / f"requests-reframe-{SURFACE}.jsonl", b"".join(_line(r) for r in requests))
    return {"failed_first": failed, "requests": len(requests)}


def _label(content: str | None, condition: str) -> str | None:
    if content is None:
        return None
    if condition == "reasoned":
        tail = content.rsplit("最終回答", 1)[-1]
        found = _OBJECT.findall(tail) or _OBJECT.findall(content)
        if not found:
            return None
        content = found[-1]
    try:
        value = json.loads(content.strip())
    except json.JSONDecodeError:
        return None
    label = value.get("label") if type(value) is dict else None
    return label if label in LABELS else None


def _shape(formula: Formula) -> str:
    """The logical skeleton with every name erased."""
    if isinstance(formula, FormulaAtom):
        return "x" if formula.is_variable else "c"
    if isinstance(formula, FormulaNot):
        return "¬" + _shape(formula.child)
    if isinstance(formula, FormulaQuantifier):
        return ("A" if formula.kind == "forall" else "E") + "(" + _shape(formula.body) + ")"
    operator = {FormulaAnd: "&", FormulaOr: "v", FormulaImplies: ">"}[type(formula)]
    return "(" + _shape(formula.left) + operator + _shape(formula.right) + ")"


def _unify(read: Formula, gold: Formula, names: dict, used: dict) -> bool:
    """Same skeleton and a consistent one-to-one renaming of predicates and constants."""
    if type(read) is not type(gold):
        return False
    if isinstance(read, FormulaAtom):
        if read.is_variable != gold.is_variable:
            return False
        pairs = [("p", read.predicate, gold.predicate)] + ([] if read.is_variable else [("c", read.term, gold.term)])
        for kind, mine, theirs in pairs:
            if names.setdefault((kind, mine), theirs) != theirs or used.setdefault((kind, theirs), mine) != mine:
                return False
        return True
    if isinstance(read, FormulaNot):
        return _unify(read.child, gold.child, names, used)
    if isinstance(read, FormulaQuantifier):
        return read.kind == gold.kind and _unify(read.body, gold.body, names, used)
    return _unify(read.left, gold.left, names, used) and _unify(read.right, gold.right, names, used)


def _hybrid(q: dict, records: dict) -> tuple[dict, list]:
    count = len(q["facts"]) + 1
    contents = [_content(records.get(f"{q['id']}#{i:02d}")) for i in range(count)]
    if any(c is None for c in contents):
        return {"label": None, "reason": "missing or unusable read reply"}, []
    try:
        formulas = [parse_formula(c) for c in contents]
    except FormulaParseError as error:
        return {"label": None, "reason": f"parse: {error}"}, []
    try:
        label = decide(formulas[:-1], formulas[-1])
    except Unsupported as error:
        return {"label": None, "reason": f"unsupported: {error}"}, formulas
    return {"label": label}, formulas


def _hybrid_checked(q: dict, records: dict) -> tuple[dict, list]:
    """Version 3: a fact whose reading is unreadable or fails ``check_reading`` is left out
    (fewer facts can only prove less); a hypothesis that does is a failure. Constants are
    compared by their bare names (「あの変換規則」 = 「この変換規則」)."""
    sentences = [sentence for _, sentence in q["facts"]] + [q["hypothesis"]]
    formulas, facts, dropped, hypothesis = [], [], [], None
    for i, sentence in enumerate(sentences):
        content = _content(records.get(f"{q['id']}#{i:02d}"))
        try:
            formula = None if content is None else parse_formula(content)
        except FormulaParseError:
            formula = None
        failed = ["unreadable"] if formula is None else check_reading(sentence, formula)
        formulas.append(None if formula is None else canonical(formula))
        if i < len(sentences) - 1:
            if failed:
                dropped.append({"fact": i, "failed": failed})
            else:
                facts.append(formulas[-1])
        elif failed:
            kind = "parse" if failed == ["unreadable"] else "check"
            return {"label": None, "reason": f"{kind}: hypothesis {'/'.join(failed)}", "dropped": dropped}, formulas
        else:
            hypothesis = formulas[-1]
    try:
        label = decide(facts, hypothesis)
    except Unsupported as error:
        return {"label": None, "reason": f"unsupported: {error}", "dropped": dropped}, formulas
    return {"label": label, "dropped": dropped}, formulas


def _outcome(gold: str, label: str | None) -> str:
    if label is None:
        return "failed"
    return "right" if label == gold else "wrong"


def score(output: Path, result_name: str = "result.json") -> dict:
    output = Path(output).resolve()
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in _read(output / "questions.jsonl")}
    gold = {g["id"]: g for g in _read(output / "gold.jsonl")}
    report = {"contract": CONTRACT, "set": settings["set"], "models": {}}
    for directory in sorted(p for p in (output / "responses").iterdir() if p.is_dir()):
        model = directory.name
        stored = {stage: _stored(output, model, stage, settings["configs"])
                  for stage in ("direct", "reasoned", "vocab", "read")}
        per_question, reading, dropped = {}, Counter(), Counter()
        checked = settings.get("reader_version", 1) >= 3
        framed = settings.get("reader_version", 1) >= 4
        if framed:
            replies = [{k: _content(r) for k, r in _stored(output, model, stage, [SURFACE]).items()}
                       for stage in FRAME_STAGES]
        for qid, q in questions.items():
            g = gold[qid]
            entry = {"config": q["config"], "gold": g["label"]}
            for condition in ("direct", "reasoned"):
                record = stored[condition].get(qid)
                entry[condition] = None if record is None else _label(_content(record), condition)
            if framed:
                hybrid, formulas = answer_framed(q, *replies) if replies[0] else ({"label": None, "reason": "not read"}, [])
            elif not stored["read"]:
                hybrid, formulas = {"label": None, "reason": "not read"}, []
            else:
                hybrid, formulas = (_hybrid_checked if checked else _hybrid)(q, stored["read"])
            entry["hybrid"] = hybrid["label"]
            entry["hybrid_reason"] = hybrid.get("reason")
            if checked:
                entry["facts_dropped"] = hybrid.get("dropped", [])
                dropped["facts"] += len(q["facts"])
                for item in entry["facts_dropped"]:
                    dropped["dropped"] += 1
                    for check in item["failed"]:
                        dropped[check] += 1
            try:
                gold_formulas = [parse_formula(t) for t in g["facts_formula"]] + [parse_formula(g["hypothesis_formula"])]
                entry["oracle"] = decide(gold_formulas[:-1], gold_formulas[-1])
            except (FormulaParseError, Unsupported):
                gold_formulas, entry["oracle"] = None, None
            if formulas and gold_formulas and len(formulas) == len(gold_formulas):
                names, used = {}, {}
                skeleton = [a is not None and _shape(a) == _shape(b) for a, b in zip(formulas, gold_formulas)]
                exact = all(a is not None and _unify(a, b, names, used) for a, b in zip(formulas, gold_formulas))
                reading["problems_compared"] += 1
                reading["sentences"] += len(skeleton)
                reading["skeleton_right"] += sum(skeleton)
                reading["problem_exact"] += exact
                entry["reading_exact"] = exact
            per_question[qid] = entry
        summary = {}
        for arm in ("direct", "reasoned", "hybrid", "oracle"):
            for config in ["all"] + list(settings["configs"]):
                rows = [e for e in per_question.values() if config in ("all", e["config"])]
                outcomes = Counter(_outcome(e["gold"], e[arm]) for e in rows)
                unsafe = sum(e[arm] == "PROVED" and e["gold"] != "PROVED" for e in rows)
                confident = sum(e[arm] in ("PROVED", "DISPROVED") and e[arm] != e["gold"] for e in rows)
                summary.setdefault(arm, {})[config] = {"rows": len(rows), **{k: outcomes[k] for k in ("right", "wrong", "failed")},
                                                       "accuracy": outcomes["right"] / len(rows) if rows else None,
                                                       "unsafe_proved": unsafe, "confident_wrong": confident}
        failures = Counter((e["hybrid_reason"] or "").split(":")[0] for e in per_question.values() if e["hybrid"] is None)
        report["models"][model] = {"summary": summary, "reading": dict(reading), "hybrid_failures": dict(failures),
                                   **({"facts_dropped": dict(dropped)} if checked else {}),
                                   "per_question": per_question}
    write_new(output / result_name, (json.dumps(report, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return report


__all__ = ["CONFIGS", "CONTRACT", "SETS", "prepare", "prepare_frames", "prepare_read", "prepare_retry", "score", "select"]
