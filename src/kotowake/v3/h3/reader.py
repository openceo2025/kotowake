"""H3 prompts and grammars: per-line reading for the hybrid, one action for the LLM alone.

The reading prompt extends H1's per-line prompt with two things a dialogue needs:
``not_owns`` (a retraction, as in a correction) and short replies read in the
context of the system's previous question. Every output is constrained by a GBNF
grammar that binds from the first token; which kinds are offered depends on how
many labels and names the line (and, for a reply, the question) quotes.
"""

from __future__ import annotations

import json
import re


QUOTE = re.compile("『([^『』]+)』")
_OBJECT = re.compile(r"\{[^{}]*\}")
MAX_TOKENS = {"read": 96, "act": 48, "reason": 1500}

_OWNS = "\"owns\": 所有関係を述べる文。owner に持ち主の呼称、owned に持ち物の呼称。文の語順ではなく意味で決めてください。\n"
_OWNS_EXAMPLES = (
    "例: 「『A』と呼ばれる個体は、『B』と呼ばれる個体の持ち主です。」は owner が A、owned が B。"
    "「『A』と呼ばれる個体を持っているのは、『B』と呼ばれる個体です。」は owner が B、owned が A。"
    "「『A』と呼ばれる個体は、『B』と呼ばれる個体のものです。」は A が B の持ち物という意味なので、owner が B、owned が A。\n")
_READ = (
    "あなたは、会話の中のユーザーの一文を、決められたJSONへ書き直します。質問に答えたり、推論したりはしません。"
    "その一文に書かれていることだけを写してください。\n"
    "文の種類(type)は次のどれかです。\n"
    "\"name\": ある個体の名前を述べる文。label にその個体の呼称、name にその名前。\n"
    "{owns}"
    "\"not_owns\": 所有関係がないことを述べる文（「〜を持っているのは『A』ではありません」など）。owner と owned の決め方は owns と同じ。\n"
    "\"anchor\": 質問の起点（出発点）がどの個体かを述べる文。label にその個体の呼称。\n"
    "\"hops\": 起点から所有関係を何回たどるかを述べる文（「ちょうど2回たどる」など）。hops にその回数。\n"
    "\"focus\": 指す個体を、呼称を挙げて一つに限定する文（「指しているのは『○』だけ」「『○』のほうです」など）。label にその呼称。\n"
    "\"other\": 上のどれでもない文（あいさつ、前置き、「訂正します」、最後の問いかけなど）。\n"
    "システムの直前の質問が示されているときは、ユーザーの文はその質問への返事です。"
    "返事が名前だけ（「『○』です」）なら、質問で尋ねた個体の name として書いてください。")
# Version a was used for development run 1; version b adds worked examples for the three
# ownership sentence forms after run 1 read every "〜のものです" line backwards.
READ_VERSIONS = {"a": _READ.replace("{owns}", _OWNS), "b": _READ.replace("{owns}", _OWNS + _OWNS_EXAMPLES)}
READ_VERSION = "b"

_ROLE = ("あなたはユーザーから、個体の名前と、どの個体がどの個体の持ち主か（所有関係）を教わり、質問に答えるアシスタントです。"
         "質問は、起点の個体から所有関係を持ち主から持ち物の向きに決まった回数たどり、そこにいる個体の名前を尋ねます。"
         "訂正があれば訂正後の内容を使い、教わっていないことは仮定しません。\n")
_CHOICES = ("answer: 名前が一つに決まるとき。name にその名前。\n"
            "ask_name: 答えに必要な個体の名前をまだ教わっていないとき。about にその個体の呼称。\n"
            "ask_which: 当てはまる個体が複数いて名前が分かれ、どの個体のことか尋ねる必要があるとき。")
SYSTEM = {
    "read": READ_VERSIONS[READ_VERSION],
    "act": _ROLE + "最後のユーザーの発言に対して、次のどれか一つを選んでJSONだけを出力してください。\n" + _CHOICES,
    # The LLM alone may also think aloud first (added after development run 1 so that the
    # alone baseline is not limited to answering in one step).
    "reason": (_ROLE + "最後のユーザーの発言に対して、次のどれか一つを選びます。\n" + _CHOICES +
               "\nまず、記録をたどる道筋を短く書いて考えてください。そのあと最後の行に「最終回答: 」と書き、続けて "
               "{\"action\": \"answer\", \"name\": \"名前\"}、{\"action\": \"ask_name\", \"about\": \"呼称\"}、"
               "{\"action\": \"ask_which\"} のどれか一つのJSONだけを書いてください。"),
}


def _literal(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _json_string(text: str) -> str:
    return _literal('"' + text + '"')


def read_grammar(labels, names) -> str:
    """Typed choice for one line; a kind appears only when the quoted values can fill it."""
    rules, kinds = [], ['"{\\"type\\": \\"other\\"}"', '"{\\"type\\": \\"hops\\", \\"hops\\": " [0-3] "}"']
    label = " | ".join(_json_string(value) for value in labels)
    name = " | ".join(_json_string(value) for value in names)
    if labels:
        rules.append(f"label ::= {label}")
        kinds += ['"{\\"type\\": \\"anchor\\", \\"label\\": " label "}"',
                  '"{\\"type\\": \\"focus\\", \\"label\\": " label "}"']
    if labels and names:
        rules.append(f"name ::= {name}")
        kinds.append('"{\\"type\\": \\"name\\", \\"label\\": " label ", \\"name\\": " name "}"')
    if len(labels) >= 2:
        kinds += ['"{\\"type\\": \\"owns\\", \\"owner\\": " label ", \\"owned\\": " label "}"',
                  '"{\\"type\\": \\"not_owns\\", \\"owner\\": " label ", \\"owned\\": " label "}"']
    return "\n".join(["root ::= " + " | ".join(f"( {kind} )" for kind in kinds)] + rules)


def act_grammar(labels, names) -> str:
    return "\n".join([
        'root ::= answer | askname | askwhich',
        'answer ::= "{\\"action\\": \\"answer\\", \\"name\\": " name "}"',
        'askname ::= "{\\"action\\": \\"ask_name\\", \\"about\\": " label "}"',
        'askwhich ::= "{\\"action\\": \\"ask_which\\"}"',
        "name ::= " + " | ".join(_json_string(value) for value in names),
        "label ::= " + " | ".join(_json_string(value) for value in labels),
    ])


def _body(stage: str, messages: list[dict], grammar: str | None, system: str | None = None) -> dict:
    body = {"messages": [{"role": "system", "content": system or SYSTEM[stage]}, *messages],
            "temperature": 0, "seed": 0, "max_tokens": MAX_TOKENS[stage],
            "chat_template_kwargs": {"enable_thinking": False}}
    if grammar is not None:
        body["grammar"] = grammar
    return body


def read_body(line: str, labels, names, context: str | None = None, version: str = READ_VERSION) -> dict:
    quoted = set(QUOTE.findall(line)) | (set(QUOTE.findall(context)) if context else set())
    line_labels = [value for value in labels if value in quoted]
    line_names = [value for value in names if value in quoted]
    user = ("システムの直前の質問: " + context + "\n" if context else "") + "ユーザーの文: " + line
    return _body("read", [{"role": "user", "content": user}], read_grammar(line_labels, line_names),
                 READ_VERSIONS[version])


def act_body(history: list[dict], labels, names) -> dict:
    return _body("act", history, act_grammar(labels, names))


def reason_body(history: list[dict]) -> dict:
    """The LLM alone, free to reason in text before its final JSON (no grammar)."""
    return _body("reason", history, None)


def parse_reading(content: str | None) -> tuple | None:
    try:
        value = json.loads(content or "")
    except json.JSONDecodeError:
        return None
    if type(value) is not dict:
        return None
    fields = {"name": ("label", "name"), "owns": ("owner", "owned"), "not_owns": ("owner", "owned"),
              "anchor": ("label",), "focus": ("label",), "hops": ("hops",), "other": ()}.get(value.get("type"))
    if fields is None or any(value.get(field) is None for field in fields):
        return None
    return (value["type"], *(value[field] for field in fields))


def parse_action(content: str | None) -> dict | None:
    try:
        value = json.loads(content or "")
    except json.JSONDecodeError:
        return None
    if type(value) is not dict or value.get("action") not in ("answer", "ask_name", "ask_which"):
        return None
    return value


def parse_reasoned_action(content: str | None) -> dict | None:
    """The last JSON object after 「最終回答」 (else anywhere), reduced to the fields the action uses.

    Without a grammar the model can answer with something that is not a name (an
    individual's label, say). That is kept as said, so it scores as a wrong answer
    rather than as a failure to answer.
    """
    if content is None:
        return None
    found = _OBJECT.findall(content.rsplit("最終回答", 1)[-1]) or _OBJECT.findall(content)
    value = parse_action(found[-1]) if found else None
    if value is None:
        return None
    field = {"answer": "name", "ask_name": "about", "ask_which": None}[value["action"]]
    if field is None:
        return {"action": "ask_which"}
    if type(value.get(field)) is not str:
        return None
    return {"action": value["action"], field: value[field]}


__all__ = ["MAX_TOKENS", "READ_VERSION", "READ_VERSIONS", "SYSTEM", "act_body", "act_grammar", "parse_action",
           "parse_reading", "parse_reasoned_action", "read_body", "read_grammar", "reason_body"]
