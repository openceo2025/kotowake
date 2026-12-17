"""Prompts and grammars for reading JFLD's Japanese into formulas (H2).

Two stages, both answered by the same local LLM:

1. ``vocab``: from the whole problem, list the names of individuals (constants)
   and the property and action words (predicates), in dictionary form.
2. ``read``: one request per sentence, written as a formula in JFLD's own
   notation with the listed words inside braces, e.g.
   ``(x): {赤い}x -> ¬({甘い}{そのトマト} & {丸い}{そのトマト})``. A GBNF grammar,
   binding from the first token, allows only the stage-1 words, so a predicate
   is spelled the same way in every sentence. ``kotowake.v2.fld.formula``
   parses the result unchanged.

The worked examples in the prompt use invented words (トマト, キュウリ); they were
written from the notation, not copied from any JFLD row.
"""

from __future__ import annotations

import json
import re


FACT = re.compile(r"(?<!\S)(fact\d+)\s*:")
LABELS = ("PROVED", "DISPROVED", "UNKNOWN")
MAX_TOKENS = {"direct": 32, "reasoned": 1500, "vocab": 400, "read": 200}

TASK = ("次の問題では、事実の一覧と仮説が与えられます。事実だけを使って論理的に考え、"
        "仮説が証明できるなら PROVED、仮説の否定が証明できるなら DISPROVED、どちらも証明できないなら UNKNOWN と答えてください。"
        "事実に書かれていないことは仮定しないでください。")
SYSTEM = {
    "direct": TASK + "出力は指定されたJSONだけにしてください。",
    "reasoned": TASK + "まず、仮説を証明または反証できる事実のつながりを短く書いて考えてください。"
                       "最後の行に「最終回答: 」と書き、続けて {\"label\": \"PROVED\"} のようなJSONを一つだけ書いてください。",
    "vocab": (
        "次の問題に出てくる語を書き出します。問題を解く必要はありません。\n"
        "constants: 「その〜」「この〜」「あの〜」のように、特定の一つの個体を指す呼び名。文に書かれたとおりに写してください。\n"
        "predicates: 個体の性質や動作を表す語。辞書の形（例: 「赤い」「走る」「出力出来る」「学校」）で書き、"
        "否定（「〜ない」「〜でない」）や「である」「だ」「な」などの語尾は付けません。"
        "同じ語の言い方違い（「赤い」「赤くない」「赤ければ」）は一つにまとめ、漏れなく書き出してください。"),
    "read": (
        "日本語の一文を、論理式に書き直します。問題を解く必要はありません。その文に書かれていることだけを写してください。\n"
        "書き方: 述語と個体は与えられた語の一覧から選び、{述語}{個体} と書きます。\n"
        "¬ は否定、& は「かつ」、v は「または」、-> は「ならば」です。\n"
        "(x): は「すべてのものについて」、(Ex): は「あるものについて」で、そのものは x と書きます（例: {赤い}x）。\n"
        "決まり:\n"
        "・「〜ということは誤りである／嘘である／偽である／間違っている／事実と異なる／成り立たない／成り立つということはない」は、"
        "その前の内容全体の否定 ¬(...) です。「〜ということは本当だ／正しい／真実である／成り立つ／事実だ」は否定しません。\n"
        "・「もし」「仮に」「〜とすれば」「〜なら」の条件に「なんらかのもの」「あるもの」「何か」「「〜」ものがある」が出てきたら (x): を使います。\n"
        "・条件の外で「「〜」ものはある」「何らかのものは〜だ」と述べるときは (Ex): を使います。「すべてのものは〜」は (x): です。\n"
        "・「それ」は、同じ文の中で直前に出てきた個体（または x）を指します。\n"
        "・「かつ／加えて／おまけに／一方で／けれど／が／しかし／〜て／〜し」は &、「か／あるいは／もしくは／または」は v です。\n"
        "例（語の一覧: 個体 そのトマト, あのキュウリ / 述語 赤い, 甘い, 丸い, 野菜）:\n"
        "そのトマトは赤い → {赤い}{そのトマト}\n"
        "そのトマトは赤くない → ¬{赤い}{そのトマト}\n"
        "そのトマトは赤くないがしかし甘い → (¬{赤い}{そのトマト} & {甘い}{そのトマト})\n"
        "あのキュウリは丸いかあるいは甘いかあるいは両方ともだ → ({丸い}{あのキュウリ} v {甘い}{あのキュウリ})\n"
        "もしそのトマトが赤いならばあのキュウリは甘い → {赤い}{そのトマト} -> {甘い}{あのキュウリ}\n"
        "もしなんらかのものが赤いとすればそれは甘い → (x): {赤い}x -> {甘い}x\n"
        "もし仮にあるものが赤くないかそれは丸いとするとそれは甘い → (x): (¬{赤い}x v {丸い}x) -> {甘い}x\n"
        "すべてのものは野菜だ → (x): {野菜}x\n"
        "「赤い」ものはある → (Ex): {赤い}x\n"
        "「何らかのものは甘い」ということは本当だ → (Ex): {甘い}x\n"
        "「そのトマトは赤いし甘い」ということは誤りである → ¬({赤い}{そのトマト} & {甘い}{そのトマト})\n"
        "もし「丸い」ものがあるならばそのトマトは甘い → (x): {丸い}x -> {甘い}{そのトマト}\n"
        "もしなんらかのものは丸いとすれば「そのトマトは甘くない一方で赤い」ということは嘘である → "
        "(x): {丸い}x -> ¬(¬{甘い}{そのトマト} & {赤い}{そのトマト})"),
}


# Version 2, written after development run 1 (validation only). The rules come from a
# survey of how JFLD's validation split phrases each formula shape; the worked examples
# still use invented words. Version 1 is kept above for the record of run 1.
_VOCAB_V2 = (
    "次の問題に出てくる語を書き出します。問題を解く必要はありません。\n"
    "constants: 「その〜」「この〜」「あの〜」の形で、特定の一つの個体を指す呼び名。「その」「この」「あの」から、文に書かれたとおりに写してください。"
    "「それ」「何か」「あるもの」「なんらかの物」のように特定の個体を指さない言葉や、「その」などが付かない語は入れません。\n"
    "predicates: 個体の性質や動作を表す語。否定のない辞書の形（例: 「赤い」「走る」「出力出来る」「学校」）で書きます。"
    "「〜ない」「〜でない」「〜ということはない」の否定や、「である」「だ」などの語尾は外します。"
    "「その」などが付かずに主語になっている語（「野菜は甘い」の「野菜」）も predicates です。"
    "同じ語の言い方違い（「赤い」「赤くない」「赤ければ」「赤し」）は一つにまとめ、漏れなく書き出してください。"
    "「成り立つ」「本当」「真実」「誤り」「嘘」「事実」「正しい」「間違い」のように文の真偽を述べる言葉や、"
    "「もし」「仮に」「ある」「もの」「それ」「すべて」は入れません。")
_READ_V2_EXAMPLES = (
    ("そのトマトは赤い", "{赤い}{そのトマト}"),
    ("そのトマトは赤くない", "¬{赤い}{そのトマト}"),
    ("あのキュウリは野菜でない", "¬{野菜}{あのキュウリ}"),
    ("あのキュウリは実るということはない", "¬{実る}{あのキュウリ}"),
    ("そのトマトは赤くないがしかし甘い", "(¬{赤い}{そのトマト} & {甘い}{そのトマト})"),
    ("あのキュウリは丸いかあるいは甘いか両方ともだ", "({丸い}{あのキュウリ} v {甘い}{あのキュウリ})"),
    ("もしそのトマトが赤いならばあのキュウリは甘い", "{赤い}{そのトマト} -> {甘い}{あのキュウリ}"),
    ("仮にそのトマトが実らないとすると赤くないし丸い", "¬{実る}{そのトマト} -> (¬{赤い}{そのトマト} & {丸い}{そのトマト})"),
    ("「そのトマトは赤いし甘い」ということは誤りである", "¬({赤い}{そのトマト} & {甘い}{そのトマト})"),
    ("「あのキュウリは甘くない」ということは本当だ", "¬{甘い}{あのキュウリ}"),
    ("「そのトマトは甘くない」ということは成り立たない", "¬(¬{甘い}{そのトマト})"),
    ("「「あのキュウリは丸い」ということは嘘だ」ということは間違いでない", "¬{丸い}{あのキュウリ}"),
    ("もしなんらかのものが赤いとすればそれは甘い", "(x): {赤い}x -> {甘い}x"),
    ("仮にとある物は丸くないならば赤いし甘い", "(x): ¬{丸い}x -> ({赤い}x & {甘い}x)"),
    ("もし「丸い」ものがあるならばそのトマトは甘くない", "(x): {丸い}x -> ¬{甘い}{そのトマト}"),
    ("とある物は甘くない", "(Ex): ¬{甘い}x"),
    ("「赤い」ものはある", "(Ex): {赤い}x"),
    ("「なにがしかのものは丸い」ということは成り立つ", "(Ex): {丸い}x"),
    ("あらゆるものは野菜だ", "(x): {野菜}x"),
    ("甘い物は丸くない", "(x): {甘い}x -> ¬{丸い}x"),
    ("野菜は甘くないけど赤い", "(x): {野菜}x -> (¬{甘い}x & {赤い}x)"),
    ("もし野菜が赤いならそれは甘い", "(x): ({野菜}x & {赤い}x) -> {甘い}x"),
)
_READ_V2 = (
    "日本語の一文を、論理式に書き直します。問題を解く必要はありません。その文に書かれていることだけを写してください。\n"
    "書き方: 述語と個体は与えられた語の一覧から選び、{述語}{個体} と書きます。一覧の述語は否定のない形です。\n"
    "¬ は否定、& は「かつ」、v は「または」、-> は「ならば」です。"
    "(x): は「すべてのものについて」、(Ex): は「あるものについて」で、そのものは x と書きます。x は (x): か (Ex): の中でだけ使えます。\n"
    "決まり:\n"
    "・「〜ない」「〜でない」「〜ではない」「〜ということはない」は ¬ です。\n"
    "・「「A」ということは」の後の言葉で、A をそのまま使うか否定するかが決まります。"
    "「本当だ／正しい／真実だ／事実だ／確かだ／成り立つ／誤りでない／間違いでない／嘘でない／偽でない／誤っていない」なら A のまま、"
    "「誤りだ／間違いだ／嘘だ／偽だ／誤っている／間違っている／事実と異なる／成り立たない／本当でない／正しくない／"
    "真実でない／事実でない／確かでない／成り立つということはない」なら ¬(A) です。「」が重なるときは内側から順に決めます。\n"
    "・「その〜」「この〜」「あの〜」は個体です。「それ」と省略された主語は、同じ文の中で直前に出てきた個体（または x）です。\n"
    "・「なんらかのもの」「何らかの物」「なにか」「何か」「あるもの」「とある物」「なにがしかの物」のような特定しないものが、"
    "「もし」「仮に」「〜なら」「〜ならば」「〜とすれば」「〜としたら」「〜とすると」「〜れば」の条件の中に出てきたら、"
    "文全体を (x): にして、そのものと「それ」を x と書きます。「「丸い」ものがあるなら」「野菜があるなら」も (x): です。\n"
    "・特定しないものが条件の外で主語になるとき（「とある物は〜」「「〜」ものはある」）は (Ex): です。"
    "「あらゆるもの」「すべて」「全て」「どれもこれも」は (x): です。\n"
    "・「その」「この」「あの」が付かない語が主語のとき（「甘い物は〜」「野菜は〜」）は、その語に当てはまるすべてのものについて述べています。"
    "(x): {その語}x -> ... と書き、条件の中なら (x): ({その語}x & ...) -> ... と書きます。\n"
    "・「し」「て」「で」「かつ」「加えて」「おまけに」「さらに」「しかも」「その上」「それに」「また」「一方で」「けれど」「けど」「が」「しかし」は & 、"
    "「か」「あるいは」「もしくは」「または」は v です（「〜か両方ともだ」「〜かどちらもだ」も v）。\n"
    "例（語の一覧: 個体 そのトマト, あのキュウリ / 述語 赤い, 甘い, 丸い, 野菜, 実る）:\n"
    + "\n".join(f"{sentence} → {formula}" for sentence, formula in _READ_V2_EXAMPLES))
# Version 3 keeps the version 2 prompts. What changes is outside the model: the
# individuals listed for reading come from the text, the predicate list is checked
# against the text (``vocab.fill_predicates``), and each reading must pass
# ``checks.check_reading`` before the solver uses it.
PROMPTS = {1: SYSTEM, 2: {**SYSTEM, "vocab": _VOCAB_V2, "read": _READ_V2}}
PROMPTS[3] = PROMPTS[2]
# Version 4 does not ask the LLM for words at all: ``marks`` reads the predicates, their
# own negations and their subjects from the text, and the LLM only puts the pieces
# together (``frames``). The prompts of the LLM-alone conditions stay the same.
PROMPTS[4] = {k: v for k, v in PROMPTS[3].items() if k in ("direct", "reasoned")}
READER_VERSION = 4
WORD_LIST_VERSION = 3  # the last version whose LLM reads words from a list (``vocab``, ``read``)


def split_facts(text: str) -> list[tuple[str, str]]:
    """``fact1: ... fact2: ...`` into (id, sentence) pairs."""
    matches = list(FACT.finditer(text))
    if not matches:
        return [("fact1", text.strip())] if text.strip() else []
    return [(m.group(1), text[m.end():(matches[i + 1].start() if i + 1 < len(matches) else len(text))].strip())
            for i, m in enumerate(matches)]


def _literal(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def label_grammar() -> str:
    return 'root ::= "{\\"label\\": \\"" ( ' + " | ".join(_literal(label) for label in LABELS) + ' ) "\\"}"'


def vocab_grammar() -> str:
    return ('root ::= "{\\"constants\\": [" names? "], \\"predicates\\": [" names "]}"\n'
            'names ::= name (", " name)*\n'
            'name ::= "\\"" [^"\\\\\\n{}「」『』()]{1,24} "\\""')


def formula_grammar(predicates, constants, closed: bool = False) -> str:
    """Formulas over the listed words.

    ``closed`` (version 2) splits the grammar in two families so that ``x`` can only
    appear inside ``(x):`` or ``(Ex):``, and a quantifier cannot sit inside another
    (JFLD's validation split has no nested quantifiers). Version 1 allowed both,
    which left free variables that the solver cannot decide.
    """
    if not predicates:
        raise ValueError("a formula needs at least one predicate")
    pred = "pred ::= " + " | ".join(_literal(p) for p in predicates)
    const = " | ".join(f'"{{" {_literal(c)} "}}"' for c in constants)
    if not closed:
        term = '"x"' + (" | " + const if constants else "")
        return "\n".join([
            "root ::= formula",
            'formula ::= disj (" -> " formula)?',
            'disj ::= conj (" v " conj)*',
            'conj ::= unary (" & " unary)*',
            'unary ::= "¬" unary | "(x): " formula | "(Ex): " formula | "(" formula ")" | atom',
            'atom ::= "{" pred "}" term',
            "term ::= " + term,
            pred,
        ])
    lines = [
        "root ::= formula",
        'formula ::= disj (" -> " formula)?',
        'disj ::= conj (" v " conj)*',
        'conj ::= unary (" & " unary)*',
        'unary ::= "¬" unary | "(x): " open | "(Ex): " open | "(" formula ")"' + (' | "{" pred "}" const' if constants else ""),
        'open ::= odisj (" -> " open)?',
        'odisj ::= oconj (" v " oconj)*',
        'oconj ::= ounary (" & " ounary)*',
        'ounary ::= "¬" ounary | "(" open ")" | "{" pred "}" oterm',
        'oterm ::= "x"' + (" | const" if constants else ""),
        pred,
    ]
    if constants:
        lines.append("const ::= " + const)
    return "\n".join(lines)


def problem_text(facts: list[tuple[str, str]], hypothesis: str) -> str:
    return "事実:\n" + "\n".join(f"{fid}: {sentence}" for fid, sentence in facts) + f"\n仮説: {hypothesis}"


def _body(stage: str, user: str, grammar: str | None, version: int = WORD_LIST_VERSION) -> dict:
    body = {"messages": [{"role": "system", "content": PROMPTS[version][stage]}, {"role": "user", "content": user}],
            "temperature": 0, "seed": 0, "max_tokens": MAX_TOKENS[stage],
            "chat_template_kwargs": {"enable_thinking": False}}
    if grammar is not None:
        body["grammar"] = grammar
    return body


def problem_body(stage: str, facts, hypothesis, version: int = WORD_LIST_VERSION) -> dict:
    grammar = {"direct": label_grammar(), "reasoned": None, "vocab": vocab_grammar()}[stage]
    return _body(stage, problem_text(facts, hypothesis), grammar, version)


def parse_vocab(content: str | None) -> tuple[list[str], list[str]] | None:
    try:
        value = json.loads(content or "")
    except json.JSONDecodeError:
        return None
    if type(value) is not dict:
        return None
    clean = lambda items: list(dict.fromkeys(s.strip() for s in items if type(s) is str and s.strip()))
    predicates, constants = clean(value.get("predicates", [])), clean(value.get("constants", []))
    return (predicates, constants) if predicates else None


def read_body(sentence: str, predicates, constants, version: int = WORD_LIST_VERSION) -> dict:
    user = ("語の一覧: 個体 " + (", ".join(constants) if constants else "（なし）") + " / 述語 " + ", ".join(predicates)
            + "\n文: " + sentence)
    return _body("read", user, formula_grammar(predicates, constants, closed=version >= 2), version)


__all__ = ["LABELS", "MAX_TOKENS", "PROMPTS", "READER_VERSION", "SYSTEM", "formula_grammar", "label_grammar",
           "parse_vocab", "problem_body", "problem_text", "read_body", "split_facts", "vocab_grammar"]
