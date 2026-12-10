import json
import re

import pytest

from kotowake.v2.fld.formula import parse_formula
from kotowake.v3.h2 import runner
from kotowake.v2.fld.formula import FormulaAtom, FormulaNot, FormulaQuantifier
from kotowake.v3.h2.reader import (PROMPTS, SYSTEM, formula_grammar, label_grammar, parse_vocab, problem_body, read_body,
                                   split_facts, vocab_grammar)
from kotowake.v3.h2.vocab import normalize_vocab


def test_split_facts_and_bodies():
    text = "fact1: そのトマトは赤い fact2: もしそのトマトが赤いならば甘い fact10: 「赤い」ものはある"
    facts = split_facts(text)
    assert facts == [("fact1", "そのトマトは赤い"), ("fact2", "もしそのトマトが赤いならば甘い"), ("fact10", "「赤い」ものはある")]
    direct = problem_body("direct", facts, "そのトマトは甘い")
    assert direct["grammar"] == label_grammar() and "PROVED" in direct["grammar"]
    assert "grammar" not in problem_body("reasoned", facts, "そのトマトは甘い")
    assert problem_body("vocab", facts, "x")["grammar"] == vocab_grammar()
    body = read_body("そのトマトは赤い", ["赤い", "甘い"], ["そのトマト"])
    assert body["messages"][1]["content"].endswith("文: そのトマトは赤い")
    assert '"{" "そのトマト" "}"' in body["grammar"] and '"赤い" | "甘い"' in body["grammar"]
    assert '"x"' in formula_grammar(["赤い"], []) and "{" not in formula_grammar(["赤い"], []).split("term ::=")[1].split("\n")[0]
    with pytest.raises(ValueError):
        formula_grammar([], ["そのトマト"])


def test_every_worked_example_in_the_prompt_parses():
    examples = [line.split(" → ", 1)[1] for line in SYSTEM["read"].splitlines() if " → " in line]
    assert len(examples) >= 12
    for example in examples:
        parse_formula(example)


def _free_variable(formula, bound=False) -> bool:
    if isinstance(formula, FormulaAtom):
        return formula.is_variable and not bound
    if isinstance(formula, FormulaQuantifier):
        return _free_variable(formula.body, True)
    if isinstance(formula, FormulaNot):
        return _free_variable(formula.child, bound)
    return _free_variable(formula.left, bound) or _free_variable(formula.right, bound)


def test_version_2_examples_are_closed_and_the_grammar_keeps_x_inside_quantifiers():
    v2 = PROMPTS[2]
    assert PROMPTS[1] is SYSTEM and v2["direct"] == SYSTEM["direct"] and v2["reasoned"] == SYSTEM["reasoned"]
    examples = [line.split(" → ", 1)[1] for line in v2["read"].splitlines() if " → " in line]
    assert len(examples) >= 20
    for example in examples:
        assert not _free_variable(parse_formula(example)), example
    closed = formula_grammar(["赤い"], ["そのトマト"], closed=True)
    rules = dict(line.split(" ::= ", 1) for line in closed.splitlines())
    assert '"x"' not in rules["unary"] and '"x"' in rules["oterm"] and "(x)" not in rules["ounary"]
    assert '"{" pred "}" const' in rules["unary"] and rules["const"] == '"{" "そのトマト" "}"'
    bare = formula_grammar(["赤い"], [], closed=True)
    assert "const" not in bare and '"{" pred "}"' not in dict(line.split(" ::= ", 1) for line in bare.splitlines())["unary"]
    body = read_body("そのトマトは赤い", ["赤い"], ["そのトマト"])
    assert body["grammar"] == closed and body["messages"][0]["content"] == v2["read"]
    assert read_body("そのトマトは赤い", ["赤い"], ["そのトマト"], version=1)["messages"][0]["content"] == SYSTEM["read"]
    assert problem_body("vocab", [("fact1", "x")], "y")["messages"][0]["content"] == v2["vocab"]


def test_vocabulary_clean_up_without_the_analyser():
    predicates, constants, log = normalize_vocab(
        ["赤い", "赤くない", "長し", "長い", "野菜でない", "野菜", "実るということはない", "成り立つ", "〜である", "交渉す", "交渉する"],
        ["そのトマトは", "それ", "何か", "あるもの", "その上", "キュウリ", "甘い物", "建造物"])
    assert predicates == ["赤い", "長い", "野菜", "実る", "交渉する", "キュウリ", "甘い", "建造物"]
    assert constants == ["そのトマト"]
    changes = {(e["change"], e["from"]) for e in log}
    assert ("negation", "赤くない") in changes and ("variant merged", "長し") in changes
    assert ("frame word dropped", "成り立つ") in changes and ("constant dropped", "それ") in changes
    assert ("constant moved to predicates", "キュウリ") in changes


def test_vocabulary_clean_up_with_the_analyser():
    pytest.importorskip("fugashi")
    predicates, _, _ = normalize_vocab(["着せ掛けない", "比喩しない", "長たらしくない", "おっかない", "暗しない", "暗い"], [])
    assert predicates == ["着せ掛ける", "比喩する", "長たらしい", "おっかない", "暗い"]


def test_parse_vocab_is_strict():
    assert parse_vocab('{"constants": ["そのトマト"], "predicates": ["赤い", "赤い", " 甘い "]}') == (["赤い", "甘い"], ["そのトマト"])
    assert parse_vocab('{"constants": [], "predicates": []}') is None
    assert parse_vocab("oops") is None


def test_label_parsing_and_reading_comparison():
    assert runner._label('{"label": "PROVED"}', "direct") == "PROVED"
    assert runner._label('考える。\n最終回答: {"label": "UNKNOWN"}', "reasoned") == "UNKNOWN"
    assert runner._label('{"label": "MAYBE"}', "direct") is None
    read = parse_formula("(x): {赤い}x -> ¬({甘い}{トマト} & {丸い}{トマト})")
    gold = parse_formula("(x): {A}x -> ¬({B}{a} & {C}{a})")
    assert runner._shape(read) == runner._shape(gold)
    assert runner._unify(read, gold, {}, {})
    assert not runner._unify(parse_formula("({赤い}{トマト} & {赤い}{トマト})"), parse_formula("({A}{a} & {B}{a})"), {}, {})
    assert not runner._unify(parse_formula("{赤い}x"), parse_formula("{A}{a}"), {}, {})


def _parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _reply(content):
    return {"seconds": 0.1, "status": 200, "body": {"choices": [{"message": {"content": content}}]}}


def test_prepare_read_and_score_end_to_end(tmp_path, monkeypatch):
    rows = [
        {"facts": "fact1: aは赤い fact2: もしaが赤いならばaは甘い", "hypothesis": "aは甘い",
         "facts_formula": "fact1: {A}{a} fact2: {A}{a} -> {B}{a}", "hypothesis_formula": "{B}{a}",
         "world_assump_label": "PROVED", "depth": 1},
        {"facts": "fact1: aは赤い", "hypothesis": "aは甘い", "facts_formula": "fact1: {A}{a}",
         "hypothesis_formula": "{B}{a}", "world_assump_label": "UNKNOWN", "depth": 1},
    ]
    for config in runner.CONFIGS:
        _parquet(tmp_path / f"data/benchmarks/jfld/files/{config}/validation-00000-of-00001.parquet", rows)
    monkeypatch.setitem(runner.SETS["dev"], "per_config", {"D1": 2, "D3": 2})
    with pytest.raises(PermissionError):
        runner.prepare(tmp_path, tmp_path / "t", "test")
    output = tmp_path / "run"
    settings = runner.prepare(tmp_path, output, "dev", version=2)
    assert settings["configs"] == ["D1", "D3"] and settings["requests"] == {"direct": 4, "reasoned": 4, "vocab": 4}
    questions = runner._read(output / "questions.jsonl")
    gold = {g["id"]: g for g in runner._read(output / "gold.jsonl")}
    model = output / "responses" / "m"
    model.mkdir(parents=True)
    for config in ("D1", "D3"):
        qs = [q for q in questions if q["config"] == config]
        for stage, content in (("direct", '{"label": "PROVED"}'), ("reasoned", '最終回答: {"label": "UNKNOWN"}'),
                               ("vocab", '{"constants": ["そのa", "それ"], "predicates": ["赤い", "赤くない", "甘い", "成り立つ"]}')):
            (model / f"{stage}-{config}.jsonl").write_bytes(b"".join(runner._line({"id": q["id"], **_reply(content)}) for q in qs))
    manifest = runner.prepare_read(output, "m")
    assert manifest["requests"]["read"] == 2 * (3 + 2) and manifest["vocabulary_unusable"] == []
    assert settings["reader_version"] == manifest["reader_version"] == 2
    cleaned = runner._read(output / "vocab-cleaned-m.jsonl")
    assert len(cleaned) == 4 and all(c["predicates"] == ["赤い", "甘い"] and c["constants"] == ["そのa"] for c in cleaned)
    for config in ("D1", "D3"):
        records = []
        for q in (q for q in questions if q["config"] == config):
            formulas = gold[q["id"]]["facts_formula"] + [gold[q["id"]]["hypothesis_formula"]]
            records += [{"id": f"{q['id']}#{i:02d}", **_reply(f)} for i, f in enumerate(formulas)]
        (model / f"read-{config}.jsonl").write_bytes(b"".join(runner._line(r) for r in records))
    report = runner.score(output)
    summary = report["models"]["m"]["summary"]
    assert summary["hybrid"]["all"]["right"] == 4 and summary["oracle"]["all"]["right"] == 4
    assert summary["direct"]["all"]["right"] == 2 and summary["direct"]["all"]["unsafe_proved"] == 2
    assert summary["reasoned"]["all"]["right"] == 2
    assert report["models"]["m"]["reading"]["problem_exact"] == 4


def test_version_3_checks_reject_readings_that_cannot_be_what_the_sentence_says():
    pytest.importorskip("fugashi")
    from kotowake.v3.h2.checks import canonical, check_reading

    def failed(sentence, formula):
        return check_reading(sentence, parse_formula(formula))

    assert failed("そのトマトは赤くない", "{赤い}{そのトマト}") == ["negation parity"]
    assert failed("そのトマトは赤くない", "¬{赤い}{そのトマト}") == []
    assert failed("そのトマトは赤いし甘い", "{赤い}{そのトマト} -> {甘い}{そのトマト}") == ["conditional"]
    assert failed("もしそのトマトが赤いならば甘い", "{赤い}{そのトマト} -> {甘い}{そのトマト}") == []
    assert failed("このトマトは甘い", "(Ex): {甘い}x") == ["names"]
    assert failed("このトマトは甘い", "{甘い}{あのキュウリ}") == ["grounded", "names"]
    assert failed("「このトマトは甘い」ということは誤りだ", "¬{甘い}{このトマト}") == []
    assert failed("「このトマトは甘くない」ということは間違いでない", "¬{甘い}{このトマト}") == []  # three negations
    assert failed("「あのキュウリは丸い」ということは事実と異なる", "¬{丸い}{あのキュウリ}") == []
    assert failed("そのトマトは間違い易い", "{間違い易い}{そのトマト}") == []  # a word, not a negation
    assert failed("あのＡＥは赤い", "{赤い}{あのＡＥ}") == []  # the parser writes ＡＥ as AE
    assert failed("野菜は甘い", "(x): {野菜}x -> {甘い}x") == []
    assert canonical(parse_formula("{赤い}{このトマト} -> (x): {甘い}x")) == parse_formula("{赤い}{トマト} -> (x): {甘い}x")


def test_version_3_words_from_the_text():
    pytest.importorskip("fugashi")
    from kotowake.v3.h2.vocab import fill_predicates, text_constants, text_mentions, text_predicates

    sentences = ["あの変換規則は赤い", "もしこの変換規則が赤いならばその上甘い"]
    assert text_mentions(sentences) == ["あの変換規則", "この変換規則"]
    assert text_constants(sentences) == ["変換規則"]
    assert text_constants(["そのトマトは赤いしその上甘い"]) == ["トマト"]  # 「その上」 is a connective
    assert text_predicates(["そのトマトは赤くないしその上甘い", "「何らかのものは丸い」ということは事実と異なる",
                            "比喩しない物は野菜だ"]) == ["赤い", "甘い", "丸い", "比喩する", "野菜"]
    predicates, log = fill_predicates(["この暑さは赤くない", "このトマトは漲る"], ["暑さ", "赤い"])
    assert predicates == ["赤い", "漲る"]
    assert log == [{"change": "name taken out of the predicates", "from": "暑さ"},
                   {"change": "added from the text", "to": "漲る"}]


def test_version_3_end_to_end_leaves_out_facts_that_fail_the_checks(tmp_path, monkeypatch):
    pytest.importorskip("fugashi")
    rows = [
        {"facts": "fact1: そのトマトは赤い fact2: もしそのトマトが赤いならばそのトマトは甘い fact3: あのキュウリは丸くない",
         "hypothesis": "このトマトは甘い", "facts_formula": "fact1: {A}{a} fact2: {A}{a} -> {B}{a} fact3: ¬{C}{b}",
         "hypothesis_formula": "{B}{a}", "world_assump_label": "PROVED", "depth": 1},
        {"facts": "fact1: そのトマトは赤い", "hypothesis": "そのトマトは甘い", "facts_formula": "fact1: {A}{a}",
         "hypothesis_formula": "{B}{a}", "world_assump_label": "UNKNOWN", "depth": 1},
    ]
    for config in runner.CONFIGS:
        _parquet(tmp_path / f"data/benchmarks/jfld/files/{config}/validation-00000-of-00001.parquet", rows)
    monkeypatch.setitem(runner.SETS["dev"], "per_config", {"D1": 2, "D3": 2})
    output = tmp_path / "run"
    settings = runner.prepare(tmp_path, output, "dev", version=3)
    assert settings["reader_version"] == 3 and settings["system_prompts"] == PROMPTS[2]
    questions = runner._read(output / "questions.jsonl")
    model = output / "responses" / "m"
    model.mkdir(parents=True)
    vocab = '{"constants": ["そのトマト"], "predicates": ["赤い", "甘い"]}'
    for config in ("D1", "D3"):
        qs = [q for q in questions if q["config"] == config]
        (model / f"vocab-{config}.jsonl").write_bytes(b"".join(runner._line({"id": q["id"], **_reply(vocab)}) for q in qs))
    runner.prepare_read(output, "m")
    cleaned = {c["id"]: c for c in runner._read(output / "vocab-cleaned-m.jsonl")}
    first = next(q for q in questions if q["config"] == "D1" and len(q["facts"]) == 3)
    assert cleaned[first["id"]]["constants"] == ["そのトマト", "あのキュウリ", "このトマト"]
    assert cleaned[first["id"]]["predicates"] == ["赤い", "甘い", "丸い"]  # 丸い added from the text
    readings = {3: ["{赤い}{そのトマト}", "{赤い}{そのトマト} -> {甘い}{そのトマト}", "{丸い}{あのキュウリ}", "{甘い}{このトマト}"],
                1: ["{赤い}{そのトマト}", "{甘い}{そのトマト}"]}
    for config in ("D1", "D3"):
        records = []
        for q in (q for q in questions if q["config"] == config):
            texts = list(readings[len(q["facts"])])
            if config == "D3" and len(q["facts"]) == 1:
                texts[-1] = "¬{甘い}{そのトマト}"  # a hypothesis that fails the checks
            records += [{"id": f"{q['id']}#{i:02d}", **_reply(t)} for i, t in enumerate(texts)]
        (model / f"read-{config}.jsonl").write_bytes(b"".join(runner._line(r) for r in records))
    entry = runner.score(output)["models"]["m"]
    rows_by_id = entry["per_question"]
    assert rows_by_id[first["id"]]["hybrid"] == "PROVED"  # このトマト is そのトマト; fact3 is left out
    assert rows_by_id[first["id"]]["facts_dropped"] == [{"fact": 2, "failed": ["negation parity"]}]
    assert entry["summary"]["hybrid"]["D1"]["right"] == 2
    assert entry["summary"]["hybrid"]["D3"]["right"] == 1 and entry["summary"]["hybrid"]["D3"]["failed"] == 1
    assert entry["hybrid_failures"] == {"check": 1}
    assert entry["facts_dropped"] == {"facts": 8, "dropped": 2, "negation parity": 2}


def test_runner_reads_test_only_behind_the_flag():
    source = open(runner.__file__, encoding="utf-8").read()
    assert source.count('"data/benchmarks/jfld/external"') == 1
    assert 'raise PermissionError' in source
