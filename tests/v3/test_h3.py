import json

import pytest

from kotowake.v3.h3 import runner
from kotowake.v3.h3.dialogues import KINDS, build_dialogues
from kotowake.v3.h3.reader import (READ_VERSIONS, act_grammar, parse_action, parse_reading, parse_reasoned_action,
                                   read_body, read_grammar, reason_body)


def _json(fact):
    fields = {"name": ("label", "name"), "owns": ("owner", "owned"), "not_owns": ("owner", "owned"),
              "anchor": ("label",), "focus": ("label",), "hops": ("hops",), "other": ()}[fact[0]]
    return json.dumps({"type": fact[0], **dict(zip(fields, fact[1:]))}, ensure_ascii=False)


@pytest.fixture(scope="module")
def dialogues():
    return build_dialogues(20261299, 4)


def gold_readings(dialogue):
    return {f"{dialogue['id']}#t{i:02d}l{j:02d}": tuple(fact)
            for i, turn in enumerate(dialogue["turns"]) if turn["role"] == "user"
            for j, fact in enumerate(turn["facts"])}


def test_every_checkpoint_follows_from_the_gold_facts(dialogues):
    assert {d["kind"] for d in dialogues} == set(KINDS) and len(dialogues) == 16
    seen = set()
    for dialogue in dialogues:
        readings = gold_readings(dialogue)
        for index, turn in enumerate(dialogue["turns"]):
            if turn["role"] == "system" and turn["expect"]:
                assert runner.hybrid_action(dialogue, index, readings) == turn["expect"] or \
                    turn["expect"]["action"] == "ask_which" == runner.hybrid_action(dialogue, index, readings)["action"]
                seen.add((dialogue["kind"], turn["expect"]["action"]))
        roles = [t["role"] for t in dialogue["turns"]]
        assert roles[0] == "user" and all(a != b for a, b in zip(roles, roles[1:]))
    assert {("missing", "ask_name"), ("missing", "answer"), ("choice", "ask_which"), ("choice", "answer"),
            ("correction", "answer")} <= seen


def test_corrections_change_the_answer(dialogues):
    for dialogue in (d for d in dialogues if d["kind"] == "correction"):
        readings = gold_readings(dialogue)
        fix = next(i for i, t in enumerate(dialogue["turns"]) if t["role"] == "user" and "訂正します。" in t["lines"])
        last = len(dialogue["turns"]) - 1
        without = {k: (("other",) if k.startswith(f"{dialogue['id']}#t{fix:02d}") else v) for k, v in readings.items()}
        assert runner.hybrid_action(dialogue, last, without) != dialogue["turns"][last]["expect"]
        assert any(f[0] == "not_owns" for f in dialogue["turns"][fix]["facts"])


def test_grammars_offer_only_what_the_line_can_fill(dialogues):
    assert '\\"other\\"' in read_grammar([], []) and "owns" not in read_grammar(["A"], ["N"])
    assert "not_owns" in read_grammar(["A", "B"], []) and "name" in read_grammar(["A"], ["N"])
    reply = read_body("『ミナ』です。", ["X", "Y"], ["ミナ", "ソウ"], context="『X』と呼ばれる個体の名前が、まだ分かりません。")
    assert '"\\"X\\""' in reply["grammar"] and '"\\"Y\\""' not in reply["grammar"] and "name" in reply["grammar"]
    assert reply["messages"][1]["content"].startswith("システムの直前の質問:")
    grammar = act_grammar(["X"], ["ミナ"])
    assert "ask_which" in grammar and '"\\"ミナ\\""' in grammar
    assert parse_reading('{"type": "not_owns", "owner": "A", "owned": "B"}') == ("not_owns", "A", "B")
    assert parse_reading('{"type": "owns", "owner": "A"}') is None
    assert parse_action('{"action": "ask_which"}') == {"action": "ask_which"} and parse_action("x") is None


def _reply(content):
    return {"seconds": 0.1, "status": 200, "body": {"choices": [{"message": {"content": content}}]}}


def test_prepare_and_score_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(runner.SETS["dev"], "per_kind", 2)
    output = tmp_path / "run"
    settings = runner.prepare(tmp_path, output, "dev")
    dialogues = runner._read(output / "dialogues.jsonl")
    assert settings["dialogues"] == 8 and settings["checkpoints"] == 2 + 4 + 4 + 2
    model = output / "responses" / "m"
    model.mkdir(parents=True)
    act = [json.loads(line) for line in (output / "requests-act-all.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {}
    for d in dialogues:
        for i, t in enumerate(d["turns"]):
            if t["role"] == "system" and t["expect"]:
                by_id[f"{d['id']}#c{i:02d}"] = t["expect"]
    wrong = next(iter(by_id))
    replies = []
    for record in act:
        expect = by_id[record["id"]]
        if record["id"] == wrong:
            expect = {"action": "answer", "name": "ソウ" if expect.get("name") != "ソウ" else "ミナ"}
        replies.append({"id": record["id"], **_reply(json.dumps(expect, ensure_ascii=False))})
    (model / "act-all.jsonl").write_bytes(b"".join(runner._line(r) for r in replies))
    thoughts = [{"id": r["id"], **_reply("記録をたどります。\n最終回答: " + json.dumps(by_id[r["id"]], ensure_ascii=False))}
                for r in act[:-1]]
    (model / "reason-all.jsonl").write_bytes(b"".join(runner._line(r) for r in thoughts))
    reads = [{"id": rid, **_reply(_json(fact))} for d in dialogues for rid, fact in gold_readings(d).items()]
    (model / "read-all.jsonl").write_bytes(b"".join(runner._line(r) for r in reads))
    report = runner.score(output)
    entry = report["models"]["m"]
    assert entry["hybrid"]["all"]["right"] == 12 and entry["hybrid"]["all"]["wrong_answer"] == 0
    assert entry["alone"]["all"]["right"] == 11 and entry["alone"]["all"]["wrong_answer"] == 1
    assert entry["alone_reasoned"]["all"]["right"] == 11 and entry["alone_reasoned"]["all"]["failed"] == 1
    assert all(v for k, v in entry["lines"].items() if k.endswith(":lines"))
    assert entry["lines"]["reply:right"] == entry["lines"]["reply:lines"] == 4
    assert "judgement" not in entry and settings["read_version"] == "b"
    reasons = (output / "requests-reason-all.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(r)["id"] for r in reasons] == [r["id"] for r in act]
    assert all("grammar" not in json.loads(r)["payload"] for r in reasons)


def test_judgement_rule_matches_the_plan():
    def entry(alone_right, alone_wrong, hybrid_right, hybrid_wrong, reasoned=None):
        value = {"alone": {"all": {"checkpoints": 100, "right": alone_right, "wrong_answer": alone_wrong}},
                 "hybrid": {"all": {"checkpoints": 100, "right": hybrid_right, "wrong_answer": hybrid_wrong}}}
        if reasoned:
            value["alone_reasoned"] = {"all": {"checkpoints": 100, "right": reasoned[0], "wrong_answer": reasoned[1]}}
        return value
    assert runner.judge(entry(60, 20, 70, 10))["decision"] == "CONTINUE"
    assert runner.judge(entry(60, 20, 69, 10))["decision"] == "REVISIT"
    assert runner.judge(entry(60, 20, 90, 11))["decision"] == "REVISIT"
    # the strongest alone arm is the yardstick: the reasoning arm here, with fewer wrong answers
    stronger = runner.judge(entry(60, 20, 80, 4, reasoned=(66, 8)))
    assert stronger["compared_with"] == "alone_reasoned" and stronger["decision"] == "CONTINUE"
    assert runner.judge(entry(60, 20, 80, 5, reasoned=(66, 8)))["decision"] == "REVISIT"
    short = runner.judge(entry(60, 20, 75, 4, reasoned=(66, 20)))
    assert short["gain_points"] == 9.0 and short["decision"] == "REVISIT"
    tie = runner.judge(entry(60, 20, 90, 0, reasoned=(60, 10)))
    assert tie["compared_with"] == "alone_reasoned"
    assert runner.judge_action({"action": "answer", "name": "ミナ"}, {"action": "answer", "name": "ソウ"}) == "wrong_answer"
    assert runner.judge_action({"action": "answer", "name": "ミナ"}, {"action": "ask_which"}) == "wrong_ask"
    assert runner.judge_action({"action": "ask_name", "about": "A"}, None) == "failed"


def test_reasoned_actions_are_scored_as_said():
    assert parse_reasoned_action('考えます。{"action": "answer", "name": "ソウ"}\n最終回答: {"action": "answer", "name": "ミナ"}') \
        == {"action": "answer", "name": "ミナ"}
    assert parse_reasoned_action('最終回答: {"action": "ask_name", "about": "X", "note": 1}') == {"action": "ask_name", "about": "X"}
    assert parse_reasoned_action('最終回答: {"action": "ask_which", "name": null}') == {"action": "ask_which"}
    # answering with a label is a wrong answer, not a failure to answer
    label = parse_reasoned_action('最終回答: {"action": "answer", "name": "X"}')
    assert runner.judge_action({"action": "answer", "name": "ミナ"}, label) == "wrong_answer"
    assert parse_reasoned_action('最終回答: {"action": "answer", "name": null}') is None
    assert parse_reasoned_action("答えは分かりません。") is None and parse_reasoned_action(None) is None
    body = reason_body([{"role": "user", "content": "質問"}])
    assert "grammar" not in body and body["max_tokens"] == 1500 and "最終回答" in body["messages"][0]["content"]


def test_read_versions_differ_only_by_the_ownership_examples():
    a, b = READ_VERSIONS["a"], READ_VERSIONS["b"]
    assert b.startswith(a.split('"not_owns"')[0]) and b.endswith(a.split('"not_owns"')[1])
    assert "のものです。」は A が B の持ち物" in b and "のものです" not in a
    line = "『X』と呼ばれる個体は、『Y』と呼ばれる個体のものです。"
    assert read_body(line, ["X", "Y"], [], version="a")["messages"][0]["content"] == a
    assert read_body(line, ["X", "Y"], [])["messages"][0]["content"] == b
