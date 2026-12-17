import json
import re

import pytest

from kotowake.v2.fld.formula import parse_formula
from kotowake.v3.h2 import frames, runner
from kotowake.v3.h2.marks import marks, plain, symbols


def said(sentence):
    return [(m.predicate, m.negative, m.subject) for m in marks(sentence)]


def test_words_negations_and_subjects_come_from_the_text():
    assert said("もしもその畑は湿地でないとすると「この井戸は深いかそれは枯れないかまたは両方ともである」ということは嘘である") == [
        ("湿地", True, "畑"), ("深い", False, "井戸"), ("枯れる", True, "井戸")]
    assert said("その客は怒るということはないが笑い続ける") == [("怒る", True, "客"), ("笑い続ける", False, "客")]
    # A negation after the quotation is about the whole statement, not the last word.
    assert said("「その客は怒る」ということは成り立たない") == [("怒る", False, "客")]
    assert said("それは高いし古いという物はない") == [("高い", False, "x"), ("古い", False, "x")]


def test_unnamed_subjects_are_x_even_after_a_name():
    assert said("野菜は甘くない") == [("野菜", False, "x"), ("甘い", True, "x")]
    assert said("もしなんらかの物が赤いならその箱は重い") == [("赤い", False, "x"), ("重い", False, "箱")]
    assert said("もしその箱が重いなら「赤いし丸い」ものがある") == [("重い", False, "箱"), ("赤い", False, "x"), ("丸い", False, "x")]


def test_compound_predicates_stay_whole():
    assert said("その説は信用され易い") == [("信用され易い", False, "説")]
    assert said("この子はわくわくするけれどそれはむっとしない") == [("わくわくする", False, "子"), ("むっとする", True, "子")]
    assert said("その箱は彼らしい") == [("彼らしい", False, "箱")]
    assert said("その値は規則と異なるが小さい")[-1] == ("小さい", False, "値")


def test_plain_rewrites_only_real_adjectives():
    assert plain("その客は怠くらない") == "その客は怠くない"
    assert plain("その客は疎ましかない") == "その客は疎ましくない"
    assert plain("その瓶には水しかない") == "その瓶には水しかない"


def test_symbols_join_spellings_of_one_word_only():
    chosen = symbols(["長い", "長し", "交渉する", "交渉す", "賢し", "賢する", "赤い"])
    assert chosen["長し"] == "長い" and chosen["交渉す"] == "交渉する" and chosen["賢する"] == "賢し"
    assert len(set(chosen.values())) == 4


def test_the_frame_keeps_only_how_the_pieces_are_put_together():
    frame = frames.build("もしもその畑は湿地でないとすると「この井戸は深いかそれは枯れないかまたは両方だ」ということは嘘だ")
    assert frame.text == "もしもそれはAとすると「それはBかそれはCかまたは両方だ」ということは嘘だ"
    assert frame.quotes == ((1, 2),) and frame.condition and frame.negations == 1 and not frame.unnamed and not frame.trivial
    assert frames.check(frame, "(A -> ¬(B v C))") == []
    assert frames.check(frame, "(A -> (B v C))") == ["negation parity"]
    assert frames.check(frame, "(A & ¬(B v C))") == ["conditional"]
    words = {m.predicate: m.predicate for m in frame.marks}
    assert frames.assemble(frame, "(A -> ¬(B v C))", words) == parse_formula(
        "¬{湿地}{畑} -> ¬({深い}{井戸} v ¬{枯れる}{井戸})")
    assert frames.build("その井戸は深くない").trivial
    assert not frames.build("その客はさもしいし長たらしい").condition  # もし and たら inside words


def test_the_grammar_keeps_quotations_together_and_binds_x():
    rules = dict(line.split(" ::= ", 1) for line in frames.grammar(frames.build(
        "もしその畑は湿地だとすると「この井戸は深いかそれは枯れる」ということは嘘だ")).splitlines())
    assert "s0-1" not in rules and rules["root"] == "s0-2" and '" -> "' in rules["s0-2"]
    plainly = frames.grammar(frames.build("その畑は広いが遠い"))
    assert "->" not in plainly and "(x)" not in plainly
    unnamed = frames.grammar(frames.build("野菜は甘い"))
    assert unnamed.splitlines()[0].startswith('root ::= ( "(x): " | "(Ex): " ) s0-1') and "->" in unnamed
    for line in unnamed.splitlines():
        for used in re.findall(r"\bs\d-\d\b", line):
            assert f"{used} ::= " in unnamed


def test_quantified_frames_are_assembled_with_x():
    frame = frames.build("「「赤いし丸くない」物はある」ということは嘘である")
    words = {m.predicate: m.predicate for m in frame.marks}
    assert frames.assemble(frame, "¬((Ex): (A & B))", words) == parse_formula("¬((Ex): {赤い}x & ¬{丸い}x)")


@pytest.mark.parametrize("text,reply", frames.EXAMPLES)
def test_prompt_examples_use_each_letter_once_in_order(text, reply):
    letters = re.findall("[A-H]", text)
    assert letters == sorted(set(letters)) and re.findall("[A-H]", reply.replace("(Ex)", "")) == letters
    parse_formula(re.sub("[A-H](?!x)", lambda m: "{" + m.group() + "}x", reply))


def _reply(identifier, content):
    return json.dumps({"id": identifier, "seconds": 0.1, "status": 200,
                       "body": {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}}, ensure_ascii=False) + "\n"


def test_version_4_end_to_end_retries_and_leaves_out_what_still_fails(tmp_path):
    question = {"id": "D3-00001", "config": "D3", "hypothesis": "その箱は重くない",
                "facts": [["fact1", "その箱は赤い"], ["fact2", "もしその箱が赤いなら「それは重いし丸い」ということは誤りだ"],
                          ["fact3", "もし「赤い」ものがあるならその箱は丸い"], ["fact4", "その箱は遠いか近い"]]}
    gold = {"id": "D3-00001", "config": "D3", "label": "PROVED", "hypothesis_formula": "¬{B}{a}", "depth": 2,
            "facts_formula": ["{A}{a}", "{A}{a} -> ¬({B}{a} & {C}{a})", "(x): {A}x -> {C}{a}", "({D}{a} v {E}{a})"]}
    (tmp_path / "questions.jsonl").write_text(json.dumps(question, ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "gold.jsonl").write_text(json.dumps(gold, ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "settings.json").write_text(json.dumps({"set": "check", "configs": ["D3"], "reader_version": 4}), encoding="utf-8")
    assert runner.prepare_frames(tmp_path) == {"sentences": 5, "without_llm": 2, "requests": 3}
    by_text = {json.loads(line)["payload"]["messages"][1]["content"]: json.loads(line)["id"]
               for line in (tmp_path / "requests-frame-all.jsonl").read_text(encoding="utf-8").splitlines()}
    stored = tmp_path / "responses/m"
    stored.mkdir(parents=True)
    rule, exists, either = (next(v for k, v in by_text.items() if part in k) for part in ("誤り", "もの", "かB"))
    (stored / "frame-all.jsonl").write_text(
        _reply(rule, "(A -> (B & C))") + _reply(exists, "(x): (A -> B)") + _reply(either, "¬(A v B)"), encoding="utf-8")
    assert runner.prepare_retry(tmp_path, "m") == {"failed_first": 2, "requests": 2 * frames.RETRIES}
    (stored / "reframe-all.jsonl").write_text(
        _reply(rule + "r1", "(A -> (B & C))") + _reply(rule + "r2", "(A -> ¬(B & C))") + _reply(rule + "r3", "(A -> ¬(B & C))")
        + _reply(either + "r1", "¬(A v B)"), encoding="utf-8")
    entry = runner.score(tmp_path)["models"]["m"]
    result = entry["per_question"]["D3-00001"]
    assert result["hybrid"] == "PROVED" == result["oracle"]
    assert result["facts_dropped"] == [{"fact": 3, "failed": ["negation parity"]}]
    assert entry["reading"]["skeleton_right"] == 4 and entry["reading"]["sentences"] == 5


def test_fresh_problems_leave_out_the_ones_already_seen(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    for config in runner.CONFIGS:
        path = tmp_path / "data/benchmarks/jfld/files" / config / "validation-00000-of-00001.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(pa.table({"facts": ["fact1: その箱は赤い"] * 6, "hypothesis": ["その箱は赤い"] * 6,
                                 "facts_formula": ["fact1: {A}{a}"] * 6, "hypothesis_formula": ["{A}{a}"] * 6,
                                 "world_assump_label": ["PROVED"] * 6, "depth": [0] * 6}), path)
    questions, _, _ = runner.select(tmp_path, "check", {"D3": 2}, exclude={"D3": [0, 1, 2, 4]})
    assert [q["id"] for q in questions] == ["D3-00003", "D3-00005"]
