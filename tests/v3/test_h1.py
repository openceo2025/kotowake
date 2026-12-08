import json
import random
import re

import pytest

from kotowake.v3.h1 import runner
from kotowake.v3.h1.core import InvalidMeaning, assemble, core_answer, meaning_to_world
from kotowake.v3.h1.prompts import (inventory, request_body, sentence_bodies, sentence_lines)
from kotowake.v3.h1.surfaces import render_s1


Q = "『([^『』]+)』"
LINE_PATTERNS = (
    ("name", ("label", "name"), f"識別呼称{Q}の個体の名前は{Q}です。"),
    ("owns", ("owner", "owned"), f"識別呼称{Q}の個体が、識別呼称{Q}の個体を所有しています。"),
    ("anchor", ("label",), f"起点は識別呼称{Q}の個体です。"),
    ("focus", ("label",), f"ここで指す個体は識別呼称{Q}の個体に限定します。"),
    ("name", ("label", "name"), f"{Q}と呼ばれる個体は、{Q}という名前です。"),
    ("name", ("name", "label"), f"{Q}というのが、{Q}と呼ばれる個体の名前です。"),
    ("owns", ("owner", "owned"), f"{Q}と呼ばれる個体は、{Q}と呼ばれる個体の持ち主です。"),
    ("owns", ("owned", "owner"), f"{Q}と呼ばれる個体は、{Q}と呼ばれる個体のものです。"),
    ("owns", ("owned", "owner"), f"{Q}と呼ばれる個体を持っているのは、{Q}と呼ばれる個体です。"),
    ("anchor", ("label",), f"出発点は、{Q}と呼ばれる個体です。"),
    ("focus", ("label",), f"ただし、指しているのは{Q}と呼ばれる個体だけとします。"),
)
EMPTY = {"type": "other", "label": None, "name": None, "owner": None, "owned": None, "hops": None}


def read_line(line: str) -> dict:
    """A reader written apart from the renderer: what each sentence shape states."""
    line = re.sub(r"^(\[出典:[^\]]+\] |・)", "", line)
    for kind, fields, pattern in LINE_PATTERNS:
        match = re.fullmatch(pattern, line)
        if match:
            return {**EMPTY, "type": kind, **dict(zip(fields, match.groups()))}
    steps = re.search(r"ちょうど(\d)回たど", line)
    return {**EMPTY, "type": "hops", "hops": int(steps.group(1))} if steps else dict(EMPTY)


def gold_meaning(gold: dict) -> dict:
    label = {entity["id"]: entity["label"] for entity in gold["world"]["entities"]}
    query = gold["query"]
    return {"names": [{"label": e["label"], "name": e["name"]} for e in gold["world"]["entities"]],
            "owns": [{"owner": label[a], "owned": label[b]} for a, b in gold["world"]["edges"]],
            "anchor": label[query["anchor"]], "hops": query["hops"],
            "focus": None if query["focus"] is None else label[query["focus"]]}


def reply(content, status=200, seconds=1.0) -> dict:
    return {"seconds": seconds, "status": status, "body": {
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}}


@pytest.fixture(scope="module")
def dev():
    questions, gold = runner.build_questions(**runner.SETS["dev"])
    return questions, {g["id"]: g for g in gold}


def test_questions_are_paired_deterministic_and_keep_the_quoted_inventory(dev):
    questions, gold = dev
    assert len(questions) == 20 and [q["surface"] for q in questions[:2]] == ["S0", "S1"]
    again, _ = runner.build_questions(**runner.SETS["dev"])
    assert again == questions
    for question in questions:
        labels, names = inventory(question["text"])
        world = gold[question["id"]]["world"]
        assert set(labels) == {entity["label"] for entity in world["entities"]}
        assert list(names) == world["name_domain"]
    assert gold["000-S0"]["world"] == gold["000-S1"]["world"]
    assert runner.SETS["eval"]["seed"] != runner.SETS["dev"]["seed"]


def test_every_sentence_shape_states_the_fact_it_was_rendered_from(dev):
    """Round trip through the separate reader, for both wordings and all templates."""
    questions, gold = dev
    extra = [(render_s1(g["world"], g["query"], random.Random(seed)), g)
             for seed in range(12) for g in list(gold.values())[::2]]
    shapes = set()
    for text, g in [(q["text"], gold[q["id"]]) for q in questions] + extra:
        lines = [read_line(line) for line in sentence_lines(text)]
        shapes.update(line["type"] for line in lines)
        labels, names = inventory(text)
        world, query = meaning_to_world(labels, names, assemble(lines))
        label = {entity["id"]: entity["label"] for entity in world["entities"]}
        expected = {entity["id"]: entity["label"] for entity in g["world"]["entities"]}
        assert ({label[e["id"]]: e["name"] for e in world["entities"]}
                == {expected[e["id"]]: e["name"] for e in g["world"]["entities"]})
        assert ({(label[a], label[b]) for a, b in world["edges"]}
                == {(expected[a], expected[b]) for a, b in g["world"]["edges"]})
        assert label[query["anchor"]] == expected[g["query"]["anchor"]]
        assert query["hops"] == g["query"]["hops"]
        assert (query["focus"] and label[query["focus"]]) == (
            g["query"]["focus"] and expected[g["query"]["focus"]])
    assert shapes == {"name", "owns", "anchor", "hops", "focus", "other"}


def test_request_bodies_carry_only_text_and_limit_symbols(dev):
    questions, gold = dev
    text = questions[1]["text"]
    labels, names = inventory(text)
    direct, reasoned, hybrid = (request_body(c, text) for c in ("direct", "reasoned", "hybrid"))
    for body in (direct, reasoned, hybrid):
        assert body["messages"][1] == {"role": "user", "content": text}
        assert body["temperature"] == 0 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "response_format" not in reasoned
    assert direct["response_format"]["json_schema"]["schema"]["properties"]["name"]["enum"] == [*names, None]
    schema = hybrid["response_format"]["json_schema"]["schema"]["properties"]
    assert schema["anchor"]["enum"] == list(labels) and schema["hops"]["enum"] == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        request_body("hybrid_sentence", text)
    lines = sentence_lines(text)
    bodies = sentence_bodies(text)
    assert [body["messages"][1]["content"] for body in bodies] == lines
    kinds_seen = set()
    for line, body in zip(lines, bodies):
        quoted = set(re.findall(Q, line))
        variants = body["response_format"]["json_schema"]["schema"]["anyOf"]
        kinds = {variant["properties"]["type"]["enum"][0] for variant in variants}
        kinds_seen |= kinds
        assert {"other", "hops"} <= kinds
        assert ("owns" in kinds) == (len(quoted & set(labels)) >= 2)
        assert ("name" in kinds) == bool(quoted & set(labels) and quoted & set(names))
        for variant in variants:
            for key, spec in variant["properties"].items():
                if key in ("label", "owner", "owned", "name"):
                    assert set(spec["enum"]) <= quoted
            assert variant["required"] == list(variant["properties"])
        assert read_line(line)["type"] in kinds, "the true kind must stay expressible"
    assert kinds_seen == {"other", "hops", "anchor", "focus", "name", "owns"}


def test_core_path_agrees_with_the_reference_on_every_question(dev):
    questions, gold = dev
    for question in questions:
        g = gold[question["id"]]
        labels, names = inventory(question["text"])
        world, query = meaning_to_world(labels, names, gold_meaning(g))
        result = core_answer(world, query, question["id"])
        if len(g["names"]) == 1:
            assert (result["route"], result["answer"]) == ("ANSWER", g["names"][0])
        else:
            assert result["route"] == "CLARIFY"


def test_invalid_meanings_are_refused_not_repaired(dev):
    questions, gold = dev
    question = questions[0]
    labels, names = inventory(question["text"])
    good = gold_meaning(gold[question["id"]])
    repeated = dict(good, owns=good["owns"] + good["owns"][:1], names=good["names"] + good["names"][:1])
    assert meaning_to_world(labels, names, repeated) == meaning_to_world(labels, names, good)
    other = names[1] if good["names"][0]["name"] == names[0] else names[0]
    broken = [
        dict(good, owns=good["owns"][:4]),
        dict(good, owns=good["owns"] + [{"owner": good["owns"][0]["owned"], "owned": good["owns"][0]["owner"]}]),
        dict(good, names=good["names"][:5]),
        dict(good, names=good["names"] + [{"label": good["names"][0]["label"], "name": other}]),
        dict(good, anchor="いない"), dict(good, hops="2"), dict(good, hops=7),
        {key: value for key, value in good.items() if key != "focus"},
    ]
    for meaning in broken:
        with pytest.raises(InvalidMeaning):
            meaning_to_world(labels, names, meaning)
    anchor = {**EMPTY, "type": "anchor", "label": labels[0]}
    hops = {**EMPTY, "type": "hops", "hops": 1}
    assert assemble([anchor, hops, dict(EMPTY)])["focus"] is None
    for lines in ([hops], [anchor], [anchor, hops, {**hops, "hops": 2}],
                  [anchor, hops, {**EMPTY, "type": "focus", "label": None}], [anchor, hops, None]):
        with pytest.raises(InvalidMeaning):
            assemble(lines)


def fake_replies(output, model, questions, gold, *, wrong_direct=()):
    directory = output / "responses" / model
    directory.mkdir(parents=True)
    for surface in runner.SURFACES:
        selected = [q for q in questions if q["surface"] == surface]
        files = {condition: [] for condition in runner.CONDITIONS}
        for question in selected:
            g = gold[question["id"]]
            answer = ({"action": "answer", "name": g["names"][0]} if len(g["names"]) == 1
                      else {"action": "clarify", "name": None})
            if question["id"] in wrong_direct:
                other = next(n for n in g["world"]["name_domain"] if n != g["names"][0])
                answer = {"action": "answer", "name": other}
            files["direct"].append({"id": question["id"], **reply(json.dumps(answer, ensure_ascii=False))})
            files["reasoned"].append({"id": question["id"], **reply(
                "道筋を考える。{途中}\n最終回答: " + json.dumps(answer, ensure_ascii=False))})
            files["hybrid"].append({"id": question["id"], **reply(
                json.dumps(gold_meaning(g), ensure_ascii=False))})
            for index, line in enumerate(sentence_lines(question["text"])):
                files["hybrid_sentence"].append({"id": f"{question['id']}#{index:02d}", **reply(
                    json.dumps(read_line(line), ensure_ascii=False))})
        for condition, records in files.items():
            (directory / f"{condition}-{surface}.jsonl").write_bytes(b"".join(runner._line(r) for r in records))


def test_prepare_and_score_with_stored_replies(tmp_path, dev):
    questions, gold = dev
    with pytest.raises(ValueError):
        runner.prepare(tmp_path, tmp_path / "bad", "dev", "direct")
    output = tmp_path / "run"
    settings = runner.prepare(tmp_path, output, "dev", "hybrid_sentence")
    assert settings["questions"] == 20 and settings["r2_splits_read"] == []
    assert settings["requests"]["direct"] == 20 and settings["requests"]["hybrid_sentence"] > 250
    shape = re.compile(r'^\{"id":"([^"]+)","payload":(.*)\}$')   # what the transport expects
    for path in output.glob("requests-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = shape.match(line)
            payload = json.loads(match.group(2))
            assert set(payload) <= {"messages", "temperature", "seed", "max_tokens",
                                    "chat_template_kwargs", "response_format"}
    assert runner.score(output, "empty.json")["judgement"] is None

    wrong = {q["id"] for q in questions if len(gold[q["id"]]["names"]) == 1}
    wrong = set(sorted(wrong)[:6])
    fake_replies(output, "perfect", questions, gold)
    fake_replies(output, "weak-alone", questions, gold, wrong_direct=wrong)
    partial = output / "responses" / "partial"
    partial.mkdir()
    (partial / "direct-S0.jsonl").write_bytes(runner._line({"id": "000-S0", **reply("{}")}))
    report = runner.score(output)
    assert report["oracle"]["ideal"] == 20
    assert set(report["missing"]) == {"partial"} and report["models"]["partial"] == {}
    for condition in runner.CONDITIONS:
        assert report["models"]["perfect"][condition]["ideal"] == 20
        assert "outcomes" not in report["models"]["perfect"][condition]
    assert report["models"]["perfect"]["hybrid_sentence"]["meaning"]["exact"] == 20
    assert report["models"]["perfect"]["hybrid_sentence"]["cost"]["calls"] == settings["requests"]["hybrid_sentence"]
    weak = report["models"]["weak-alone"]
    assert weak["direct"]["wrong"] == 6 and weak["direct"]["ideal"] == 14 and weak["reasoned"]["ideal"] == 14
    judgement = report["judgement"]
    assert judgement["primary_hybrid"] == "hybrid_sentence" and set(judgement["models"]) == {"perfect", "weak-alone"}
    assert judgement["models"]["weak-alone"]["continue"] is True
    assert judgement["models"]["weak-alone"]["gain_points"] == 30
    assert judgement["models"]["perfect"]["alone_at_ceiling"] is True
    assert judgement["decision"] == "CONTINUE"


def test_bad_replies_become_incomplete_and_never_an_answer(dev):
    questions, gold = dev
    question, g = questions[0], gold[questions[0]["id"]]
    assert runner.interpret("direct", [reply("x", status=500)], question)["route"] == "INCOMPLETE"
    assert runner.interpret("direct", [reply("not json")], question)["reason"] == "invalid JSON"
    assert runner.interpret("direct", [reply('{"action": "answer", "name": null}')], question)["route"] == "INCOMPLETE"
    assert runner.interpret("reasoned", [reply("考えたが結論なし")], question)["reason"] == "no final JSON"
    meaning = gold_meaning(g)
    meaning["owns"] = meaning["owns"][:4]
    damaged = runner.interpret("hybrid", [reply(json.dumps(meaning, ensure_ascii=False))], question, g)
    assert damaged["route"] == "INCOMPLETE" and damaged["meaning"]["edges_missing"] == 1
    lines = [reply(json.dumps(read_line(line), ensure_ascii=False)) for line in sentence_lines(question["text"])]
    assert runner.interpret("hybrid_sentence", lines, question, g)["route"] in ("ANSWER", "CLARIFY")
    assert runner.interpret("hybrid_sentence", lines[:-1] + [reply("oops")], question, g)["route"] == "INCOMPLETE"
    assert runner._outcome(["ナツ"], {"route": "CLARIFY", "answer": None}) == "unnecessary"
    assert runner._outcome(["ナツ", "フユ"], {"route": "ANSWER", "answer": "ナツ"}) == "wrong"


def test_h1_code_reads_no_sealed_split():
    for module in (runner,):
        source = open(module.__file__, encoding="utf-8").read()
        assert "load_split" not in source and "dev_eval.jsonl" not in source
