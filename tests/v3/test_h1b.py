import json
from collections import Counter
import random
import re

import pytest

from kotowake.v3.h1 import runner as h1_runner
from kotowake.v3.h1.prompts import inventory, sentence_lines
from kotowake.v3.h1.surfaces import render_s1
from kotowake.v3.h1b import runner
from kotowake.v3.h1b.general import MAX_READINGS, answer_from_facts, combine, question_text
from kotowake.v3.h1b.surfaces import S2_NAME, S2_OWNERSHIP, s1_lines, s2_lines
from kotowake.v3.h1b.views import (fact_from_json, option_text, plain_text, v1_reading, v2_body,
                                   v2_options, v2_reading)
from kotowake.v3.research_data.world_reference import evaluate_world


Q = "『([^『』]+)』"
KANJI = {"一": 1, "二": 2, "三": 3}
S2_PATTERNS = (   # written apart from the renderer: what each S2 sentence shape states
    (f"{Q}の名は{Q}です。", lambda a, b: ("name", a, b)),
    (f"{Q}と名付けられているのは{Q}です。", lambda n, a: ("name", a, n)),
    (f"{Q}は、{Q}という名で呼ばれています。", lambda a, n: ("name", a, n)),
    (f"{Q}は{Q}に所有されています。", lambda owned, owner: ("owns", owner, owned)),
    (f"{Q}は{Q}を持っています。", lambda owner, owned: ("owns", owner, owned)),
    (f"{Q}の持ち主は{Q}です。", lambda owned, owner: ("owns", owner, owned)),
    (f"{Q}の持ち物の中に{Q}があります。", lambda owner, owned: ("owns", owner, owned)),
    (f"たどり始める個体は{Q}です。", lambda a: ("anchor", a)),
    (f"スタートは{Q}とします。", lambda a: ("anchor", a)),
    (f"その中でも、{Q}のことだけを考えます。", lambda a: ("focus", a)),
    (f"対象は{Q}に絞ります。", lambda a: ("focus", a)),
)


def read_s2(line: str) -> tuple:
    for pattern, fact in S2_PATTERNS:
        match = re.fullmatch(pattern, line)
        if match:
            return fact(*match.groups())
    if "一度もたどらず" in line:
        return ("hops", 0)
    steps = re.search(r"つながりを(\d)回進んだ", line) or re.search(r"つながりを([一二三])回たどった", line)
    if steps:
        value = steps.group(1)
        return ("hops", int(value) if value.isdigit() else KANJI[value])
    return ("other",)


def reply(content, status=200) -> dict:
    return {"seconds": 0.5, "status": status, "body": {
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3}}}


def v1_json(key) -> str:
    fields = {"name": ("label", "name"), "owns": ("owner", "owned"), "anchor": ("label",),
              "focus": ("label",), "hops": ("hops",), "other": ()}[key[0]]
    return json.dumps({"type": key[0], **dict(zip(fields, key[1:]))}, ensure_ascii=False)


@pytest.fixture(scope="module")
def questions():
    return runner.build_questions(20261299, 40)


def test_s1_lines_reproduce_h1_text_exactly(questions):
    _, gold = questions
    for index, g in enumerate(gold[::2]):
        for seed in (index, f"x{index}"):
            lines = s1_lines(g["world"], g["query"], random.Random(seed))
            assert "\n".join(line for line, _ in lines) == render_s1(g["world"], g["query"], random.Random(seed))


def test_s2_lines_state_exactly_the_rendered_fact(questions):
    qs, gold = questions
    seen = set()
    extra = [s2_lines(g["world"], g["query"], random.Random(seed)) for seed in range(30) for g in gold[:10]]
    rendered = [list(zip(sentence_lines(q["text"]), map(tuple, g["line_facts"])))
                for q, g in zip(qs, gold) if q["surface"] == "S2"]
    for lines in rendered + extra:
        for line, fact in lines:
            assert read_s2(line) == tuple(fact), line
            seen.add(line[:6])
    templates = {t.split("『")[0] or t[t.index("』") + 1:t.index("』") + 4] for t in S2_NAME + S2_OWNERSHIP}
    assert len(seen) > 15 and templates
    texts = "\n".join(line for lines in extra for line, _ in lines)
    for marker in ("に所有されています", "を持っています", "の持ち主は", "の持ち物の中に", "の名は",
                   "と名付けられている", "という名で呼ばれて", "一度もたどらず", "スタートは", "に絞ります"):
        assert marker in texts, marker


def test_questions_are_paired_and_gold_matches_the_reference(questions):
    qs, gold = questions
    assert [q["surface"] for q in qs[:4]] == ["S1", "S2", "S1", "S2"]
    assert runner.build_questions(20261299, 40) == questions
    for q, g in zip(qs, gold):
        labels, names = inventory(q["text"])
        assert set(labels) == {e["label"] for e in g["world"]["entities"]}
        assert list(names) == g["world"]["name_domain"] and set(names) == set(runner.NAMES)
        reference = evaluate_world(g["world"], g["query"])
        assert g["names"] == list(reference.names)
        result = answer_from_facts([tuple(f) for f in g["line_facts"]], names, q["id"])
        expected = ("ANSWER", g["names"][0]) if len(g["names"]) == 1 else ("CLARIFY", None)
        assert (result["route"], result["answer"]) == expected


def test_v2_offers_the_true_reading_and_only_the_line_s_values(questions):
    qs, gold = questions
    kinds = set()
    for q, g in zip(qs, gold):
        labels, names = inventory(q["text"])
        for line, truth in zip(sentence_lines(q["text"]), g["line_facts"]):
            keys = v2_options(line, labels, names)
            assert tuple(truth) in keys and keys[-1] == ("other",)
            assert keys == v2_options(line, labels, names)
            quoted = set(re.findall(Q, line))
            for key in keys:
                assert {v for v in key[1:] if isinstance(v, str)} <= quoted
            body = v2_body(line, keys, "a")
            assert body["messages"][1]["content"].startswith("文: " + line)
            enum = body["response_format"]["json_schema"]["schema"]["properties"]["choice"]["enum"]
            assert enum == [option_text(k) for k in keys] and len(set(enum)) == len(enum)
            strict = v2_body(line, keys, "b")
            assert "response_format" not in strict and strict["messages"] == body["messages"]
            assert strict["grammar"].startswith('root ::= "{\\"choice\\": \\"" ( ')
            assert all(f'"{text}"' in strict["grammar"] for text in enum)
            kinds.add(truth[0])
            assert v2_reading(reply(json.dumps({"choice": option_text(tuple(truth))}, ensure_ascii=False)),
                              keys) == tuple(truth)
    assert kinds == {"name", "owns", "anchor", "hops", "focus", "other"}
    positions = {v2_options(line, *inventory(q["text"])).index(tuple(t))
                 for q, g in zip(qs, gold) for line, t in zip(sentence_lines(q["text"]), g["line_facts"])
                 if t[0] == "owns"}
    assert len(positions) > 1, "the true ownership reading must not sit at a fixed position"


def test_readings_parse_strictly():
    assert v1_reading(reply('{"type": "owns", "owner": "A", "owned": "B"}')) == ("owns", "A", "B")
    assert v1_reading(reply('{"type": "other"}')) == ("other",)
    assert v1_reading(reply('{"type": "owns", "owner": "A"}')) is None
    assert v1_reading(reply("oops")) is None and v1_reading(reply("{}", status=500)) is None
    keys = [("owns", "A", "B"), ("other",)]
    assert v2_reading(reply('{"choice": "【なし】"}'), keys) == ("other",)
    assert v2_reading(reply('{"choice": "【回数】2回"}'), keys) is None
    assert fact_from_json({"type": "hops", "hops": 0}) == ("hops", 0)
    assert plain_text(("owns", "A", "B")) == "『A』が『B』を持っている"


def test_general_route_flags_instead_of_guessing():
    names = ("N", "M")
    base = [("anchor", "a"), ("hops", 1), ("owns", "a", "b"), ("owns", "a", "c"),
            ("name", "b", "N"), ("name", "c", "N"), ("name", "a", "M")]
    assert answer_from_facts(base, names, "x")["answer"] == "N"
    assert answer_from_facts(base + [("focus", "b")], names, "x")["answer"] == "N"
    split = [f for f in base if f != ("name", "c", "N")] + [("name", "c", "M")]
    assert answer_from_facts(split, names, "x")["route"] == "CLARIFY"
    assert answer_from_facts(base + [("focus", "a")], names, "x")["route"] == "NO_REFERENT"
    assert answer_from_facts([f for f in base if f != ("name", "c", "N")], names, "x")["route"] == "MISSING_NAME"
    assert answer_from_facts(base + [("name", "b", "M")], names, "x")["route"] == "CONTRADICTION"
    assert answer_from_facts(base + [("name", "a", "N")], names, "x")["answer"] == "N", "irrelevant conflict"
    assert answer_from_facts(base + [("anchor", "b")], names, "x")["route"] == "QUESTION_UNCLEAR"
    assert answer_from_facts([f for f in base if f[0] != "hops"], names, "x")["route"] == "QUESTION_UNCLEAR"
    cycle = [("anchor", "a"), ("hops", 2), ("owns", "a", "b"), ("owns", "b", "a"), ("name", "a", "M")]
    assert answer_from_facts(cycle, names, "x")["answer"] == "M", "no acyclicity assumption"
    many = base + [("owns", "b", "d"), ("owns", "c", "d"), ("owns", "d", "e"), ("owns", "e", "f"),
                   ("owns", "f", "g"), ("name", "d", "N")]
    assert answer_from_facts(many, names, "x")["answer"] == "N", "no edge-count assumption"


def test_combine_asks_only_when_the_reading_changes_the_answer():
    names = ("N", "M")
    fixed = [(("anchor", "a"),), (("hops", 1),), (("name", "b", "N"),), (("name", "c", "N"),),
             (("name", "a", "M"),), (("owns", "a", "c"),)]
    harmless = fixed + [(("owns", "a", "b"), ("owns", "b", "a"))]
    result = combine(harmless, names, "x")
    assert (result["route"], result["answer"], result["open_lines"]) == ("ANSWER", "N", [6])
    changing = [r for r in fixed if r != (("name", "b", "N"),)] + [(("name", "b", "M"),),
                                                                   (("owns", "a", "b"), ("owns", "c", "b"))]
    result = combine(changing, names, "x")
    assert result["route"] == "CLARIFY" and result["reason"] == "reading" and result["deciding_lines"] == [6]
    text = question_text(result, [f"line{i}" for i in range(7)], changing)
    assert "『a』が『b』を持っている" in text and "『c』が『b』を持っている" in text and "line6" in text
    pruned = fixed + [(("focus", "c"), ("focus", "z"))]
    assert combine(pruned, names, "x")["answer"] == "N", "a reading with no referent is set aside"
    lost = [(("anchor", "a"), ("other",)), (("hops", 1),), (("owns", "a", "c"),)]
    result = combine(lost, names, "x")
    assert (result["route"], result["open_lines"], result["usable"]) == ("MISSING_NAME", [0], 0), \
        "with no answerable reading, the first (V1) reading's flag is reported"
    wide = fixed + [(("owns", "a", "b"), ("owns", "b", "a"))] * 7
    assert 2 ** 7 > MAX_READINGS and combine(wide, names, "x")["route"] == "TOO_UNCERTAIN"
    single = [(f,) for (f, *_) in fixed + [(("owns", "a", "b"),)]]
    assert combine(single, names, "x")["answer"] == answer_from_facts([r[0] for r in single], names, "x")["answer"]
    for route_result in ({"route": "MISSING_NAME", "detail": ["a"]}, {"route": "NO_REFERENT"},
                         {"route": "CONTRADICTION", "detail": {"a": ["N", "M"]}},
                         {"route": "QUESTION_UNCLEAR"}, {"route": "TOO_UNCERTAIN"},
                         {"route": "CLARIFY", "reason": "several_individuals", "reached": {"a": "N", "b": "M"}}):
        assert question_text(route_result, [], []).endswith(("。", "？"))


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(runner._line(r) for r in records))


def _flip(questions_, gold):
    """A V1 error that changes the answer: one ownership line read backwards."""
    for q, g in zip(questions_, gold):
        facts = [tuple(f) for f in g["line_facts"]]
        for index, fact in enumerate(facts):
            if fact[0] == "owns":
                flipped = facts[:index] + [("owns", fact[2], fact[1])] + facts[index + 1:]
                result = answer_from_facts(flipped, inventory(q["text"])[1], q["id"])
                if result["route"] == "ANSWER" and len(g["names"]) == 1 and result["answer"] != g["names"][0]:
                    return q["id"], index, ("owns", fact[2], fact[1])
    raise AssertionError("no answer-changing flip found")


def fake_run(output, model, questions_, gold, *, v1_errors=(), v2_errors=(), wrong_direct=()):
    directory = output / "responses" / model
    v1_errors, v2_errors = dict(v1_errors), dict(v2_errors)
    for surface in runner.EVAL["surfaces"]:
        files = {condition: [] for condition in runner.SENT}
        for q, g in zip(questions_, gold):
            if q["surface"] != surface:
                continue
            labels, names = inventory(q["text"])
            answer = ({"action": "answer", "name": g["names"][0]} if len(g["names"]) == 1
                      else {"action": "clarify", "name": None})
            if q["id"] in wrong_direct:
                answer = {"action": "answer", "name": next(n for n in names if n != g["names"][0])}
            files["direct"].append({"id": q["id"], **reply(json.dumps(answer, ensure_ascii=False))})
            files["reasoned"].append({"id": q["id"], **reply("考える。\n最終回答: " + json.dumps(answer, ensure_ascii=False))})
            for index, (line, truth) in enumerate(zip(sentence_lines(q["text"]), g["line_facts"])):
                rid = f"{q['id']}#{index:02d}"
                files["hybrid_sentence"].append({"id": rid, **reply(v1_json(v1_errors.get(rid, tuple(truth))))})
                chosen = v2_errors.get(rid, tuple(truth))
                files["view2"].append({"id": rid, **reply(json.dumps({"choice": option_text(chosen)}, ensure_ascii=False))})
        for condition, records in files.items():
            _write(directory / f"{condition}-{surface}.jsonl", records)


def test_prepare_and_score_catch_a_misreading(tmp_path, monkeypatch):
    monkeypatch.setitem(runner.EVAL, "worlds", 12)
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        runner.prepare(tmp_path, tmp_path / "bad", "zz")
    settings = runner.prepare(tmp_path, output, "b")
    qs = h1_runner._read(output / "questions.jsonl")
    gold = h1_runner._read(output / "gold.jsonl")
    assert settings["questions"] == 24 and settings["r2_splits_read"] == []
    assert settings["requests"]["view2"] == settings["requests"]["hybrid_sentence"] > 300
    shape = re.compile(r'^\{"id":"([^"]+)","payload":(.*)\}$')   # what the transport expects
    for path in output.glob("requests-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            assert set(json.loads(shape.match(line).group(2))) <= {
                "messages", "temperature", "seed", "max_tokens", "chat_template_kwargs", "response_format",
                "grammar"}

    qid, index, wrong = _flip(qs, gold)
    rid = f"{qid}#{index:02d}"
    fake_run(output, "caught", qs, gold, v1_errors={rid: wrong})
    fake_run(output, "same-error", qs, gold, v1_errors={rid: wrong}, v2_errors={rid: wrong})
    report = runner.score(output)
    caught, same = report["models"]["caught"], report["models"]["same-error"]
    assert caught["per_question"][qid]["sentence"]["outcome"] == "wrong"
    assert caught["per_question"][qid]["checked"]["outcome"] in ("asked", "ideal")
    assert caught["sentence"]["wrong"] == 1 and caught["checked"]["wrong"] == 0
    assert caught["checked"]["ideal"] + caught["checked"]["asked"] == 24
    assert same["checked"]["wrong"] == 1, "a shared misreading is not caught"
    assert caught["lines"][f"{qid[-2:]}:owns"]["caught"] == 1
    if caught["per_question"][qid]["checked"]["outcome"] == "asked":
        example = caught["clarification_examples"][0]
        assert example["id"] == qid and example["sentence_outcome"] == "wrong"
        assert "どちら" not in example["question_to_user"] and "それとも" in example["question_to_user"]
    for name in ("caught", "same-error"):
        entry = report["models"][name]
        assert entry["judgement"]["decision"] == "UNDETERMINED_TOO_FEW_ERRORS"
        assert entry["direct"]["ideal"] == entry["reasoned"]["ideal"] == 24
        assert entry["sentence_h1rules"]["rows"] == 24
        assert entry["checked"]["cost"]["calls"] == 2 * entry["sentence"]["cost"]["calls"]
    partial = output / "responses" / "partial"
    _write(partial / "direct-S1.jsonl", [{"id": qs[0]["id"], **reply("{}")}])
    assert "partial" in runner.score(output, "again.json")["missing"]


def test_judgement_rule_matches_the_plan():
    def entry(sw, si, cw, ci):
        return {"sentence": {"wrong": sw, "ideal": si}, "checked": {"wrong": cw, "ideal": ci}}
    assert runner.judge(entry(3, 180, 0, 180))["decision"] == "UNDETERMINED_TOO_FEW_ERRORS"
    assert runner.judge(entry(9, 180, 4, 174))["decision"] == "CONTINUE"
    assert runner.judge(entry(9, 180, 5, 190))["decision"] == "REVISIT"
    assert runner.judge(entry(9, 180, 2, 173))["decision"] == "REVISIT"
    assert runner.judge(entry(4, 180, 2, 180))["decision"] == "CONTINUE"


def test_dev_set_copies_an_earlier_run_without_changing_it(tmp_path):
    source = tmp_path / "data/v3/h1/run-x"
    qs, gold = h1_runner.build_questions(**h1_runner.SETS["dev"])
    _write(source / "questions.jsonl", qs)
    _write(source / "gold.jsonl", gold)
    for surface in ("S0", "S1"):
        _write(source / "responses" / "m" / f"direct-{surface}.jsonl",
               [{"id": q["id"], **reply('{"action": "clarify", "name": null}')} for q in qs if q["surface"] == surface])
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    settings = runner.prepare_dev(tmp_path, tmp_path / "dev", source, "a")
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before
    assert settings["set"] == "dev" and settings["surfaces"] == ["S0", "S1"]
    assert settings["copied_from"] == "data/v3/h1/run-x"
    assert "responses/m/direct-S0.jsonl" in settings["copied_sha256"]
    lines = sum(len(sentence_lines(q["text"])) for q in qs)
    assert settings["requests"]["view2"] == lines
    with pytest.raises(FileExistsError):
        runner.prepare_dev(tmp_path, tmp_path / "dev", source, "a")


def test_h1b_reads_no_sealed_split():
    for module in (runner,):
        source = open(module.__file__, encoding="utf-8").read()
        assert "load_split" not in source and "dev_eval" not in source


def test_recheck_keeps_only_a_disagreement_that_survives_reversed_order(tmp_path, monkeypatch):
    monkeypatch.setitem(runner.EVAL, "worlds", 12)
    output = tmp_path / "run"
    runner.prepare(tmp_path, output, "c")
    qs = h1_runner._read(output / "questions.jsonl")
    gold = h1_runner._read(output / "gold.jsonl")
    qid, index, wrong = _flip(qs, gold)
    rid = f"{qid}#{index:02d}"
    truth = tuple(next(g for g in gold if g["id"] == qid)["line_facts"][index])
    other_q = next(q for q in qs if q["id"] != qid)
    other_line = next(i for i, f in enumerate(next(g for g in gold if g["id"] == other_q["id"])["line_facts"])
                      if f[0] == "owns")
    other_rid = f"{other_q['id']}#{other_line:02d}"
    other_truth = tuple(next(g for g in gold if g["id"] == other_q["id"])["line_facts"][other_line])
    # V1 misreads rid (V2 right); V2 misreads other_rid (V1 right).
    fake_run(output, "m", qs, gold, v1_errors={rid: wrong},
             v2_errors={other_rid: ("owns", other_truth[2], other_truth[1])})
    assert runner.score(output)["missing"] == {"*": ["view2r: recheck not prepared"]}
    manifest = runner.prepare_recheck(output, "m")
    assert manifest["lines"] == 2
    asked = {json.loads(line)["id"] for s in ("S1", "S2")
             for line in (output / f"requests-view2r-{s}.jsonl").read_text(encoding="utf-8").splitlines()}
    assert asked == {rid, other_rid}
    assert runner.score(output, "r0.json")["missing"]["m"] == ["view2r: 0/2"]

    def answer_again(choices):
        records = {s: [] for s in ("S1", "S2")}
        for request_id, key in choices.items():
            surface = request_id.split("#")[0][-2:]
            records[surface].append({"id": request_id, **reply(json.dumps({"choice": option_text(key)},
                                                                         ensure_ascii=False))})
        for surface, items in records.items():
            _write(output / "responses" / "m" / f"view2r-{surface}.jsonl", items)

    # V2 repeats both answers in reversed order: both disagreements stand.
    answer_again({rid: truth, other_rid: ("owns", other_truth[2], other_truth[1])})
    both = runner.score(output, "r1.json")["models"]["m"]
    assert both["recheck"] == {"rechecked": 2, "confirmed": 2}
    assert both["per_question"][qid]["checked"]["outcome"] != "wrong"
    # V2's answer on other_rid flips with the order: it is withdrawn and V1 stands.
    answer_again({rid: truth, other_rid: other_truth})
    flipped = runner.score(output, "r2.json")["models"]["m"]
    assert flipped["recheck"] == {"rechecked": 2, "confirmed": 1, "withdrawn": 1}
    assert flipped["per_question"][other_q["id"]]["checked"]["outcome"] == "ideal"
    assert flipped["checked"]["cost"]["calls"] == 2 * flipped["sentence"]["cost"]["calls"] + 2
    line_totals = Counter()
    for key, cell in flipped["lines"].items():
        if key.endswith(":all"):
            line_totals.update(cell)
    assert line_totals["withdrawn_by_recheck"] == 1 and line_totals["false_alarm"] == 0
    assert line_totals["caught"] == 1 and line_totals["kept_two"] == 1


def test_dev_reuse_requires_identical_v2_requests(tmp_path):
    source = tmp_path / "data/v3/h1/run-x"
    qs, gold = h1_runner.build_questions(**h1_runner.SETS["dev"])
    _write(source / "questions.jsonl", qs)
    _write(source / "gold.jsonl", gold)
    (source / "responses" / "m").mkdir(parents=True)
    first = runner.prepare_dev(tmp_path, tmp_path / "dev-b", source, "b")
    _write(tmp_path / "dev-b" / "responses" / "m" / "view2-S0.jsonl", [{"id": "x", **reply("{}")}])
    reused = runner.prepare_dev(tmp_path, tmp_path / "dev-c", source, "c", tmp_path / "dev-b")
    assert (tmp_path / "dev-c" / "responses" / "m" / "view2-S0.jsonl").read_bytes() == \
        (tmp_path / "dev-b" / "responses" / "m" / "view2-S0.jsonl").read_bytes()
    assert "reused:m/view2-S0.jsonl" in reused["copied_sha256"] and first["requests"] == reused["requests"]
    runner.prepare_dev(tmp_path, tmp_path / "dev-a", source, "a")
    with pytest.raises(ValueError, match="cannot be reused"):
        runner.prepare_dev(tmp_path, tmp_path / "dev-c2", source, "c", tmp_path / "dev-a")
    with pytest.raises(ValueError, match="no recheck"):
        runner.prepare_recheck(tmp_path / "dev-b", "m")
