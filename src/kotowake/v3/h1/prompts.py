"""Request bodies for the LLM conditions. Fixed before the evaluation run.

The task definition is the same in every condition, so the comparison is about
carrying the task out, not about guessing what is asked.

``hybrid`` asks for the whole record and question in one JSON. On the
development questions a small model miscopied ownership facts that way, so
``hybrid_sentence`` rewrites one line at a time and leaves the assembling to
the core side. Splitting on line breaks is the only preprocessing added.
"""

from __future__ import annotations

import re


_QUOTE = re.compile("『([^『』]+)』")
CONDITIONS = ("direct", "reasoned", "hybrid", "hybrid_sentence")
MAX_TOKENS = {"direct": 64, "reasoned": 1500, "hybrid": 900, "hybrid_sentence": 96}

TASK = (
    "記録には、個体の名前と、どの個体がどの個体の持ち主か（所有関係）が書かれています。"
    "質問は、起点（出発点）の個体から所有関係を持ち主から持ち物の向きに決まった回数だけたどり、"
    "そこにいる個体の名前を尋ねます。記録に書かれた事実だけを使ってください。\n"
    "たどり着く個体が一つなら、その名前が答えです。"
    "たどり着く個体が複数いても、全員の名前が同じなら、その名前が答えです。"
    "たどり着く個体が複数いて名前が分かれるなら、名前は一つに決まらないので、確認が必要です。"
    "「指す個体を限定する」文があれば、その個体だけを考えます。\n"
    "答える名前は、記録の最初に挙げられた二つの名前のどちらかです。個体の呼称は名前ではありません。"
)
SYSTEM = {
    "direct": TASK + "\n出力は指定されたJSONだけにしてください。名前が決まるなら action は \"answer\" で name にその名前、"
                     "確認が必要なら action は \"clarify\" で name は null です。",
    "reasoned": TASK + "\nまず、たどる道筋を短く書いて考えてください。そのあと最後の行に「最終回答: 」と書き、続けてJSONを一つだけ書いてください。"
                       "名前が決まるなら {\"action\": \"answer\", \"name\": \"その名前\"}、"
                       "確認が必要なら {\"action\": \"clarify\", \"name\": null} です。",
    "hybrid": (
        "あなたは記録と質問を、決められたJSONへ書き直します。質問に答えたり、推論したりはしません。書かれていることをそのまま写してください。\n"
        "names: 記録にある個体ごとに、呼称(label)とその名前(name)。\n"
        "owns: 所有関係を一つずつ。owner が持ち主、owned が持ち物です。文の語順ではなく意味で決めてください。\n"
        "anchor: 質問の起点（出発点）の個体の呼称。\n"
        "hops: たどる回数。\n"
        "focus: 指す個体を限定する文があればその個体の呼称、なければ null。"),
    "hybrid_sentence": (
        "あなたは、記録や質問の中の一文を、決められたJSONへ書き直します。質問に答えたり、推論したりはしません。"
        "その一文に書かれていることだけを写してください。\n"
        "文の種類(type)は次のどれかです。\n"
        "\"name\": ある個体の名前を述べる文。label にその個体の呼称、name にその名前。\n"
        "\"owns\": 所有関係を述べる文。owner に持ち主の呼称、owned に持ち物の呼称。文の語順ではなく意味で決めてください。\n"
        "\"anchor\": 質問の起点（出発点）がどの個体かを述べる文。label にその個体の呼称。\n"
        "\"hops\": 起点から所有関係を何回たどるかを述べる文（「ちょうど2回たどる」など）。hops にその回数。\n"
        "\"focus\": 指す個体を、呼称を挙げて一つに限定する文（「指す個体は『○』に限定する」「指しているのは『○』だけ」など）。label にその呼称。\n"
        "\"other\": 上のどれでもない文（前置き、名前の候補の説明、最後の問いかけなど）。"),
}


def inventory(text: str) -> tuple[tuple[str, ...], tuple[str, str]]:
    """Quoted labels in first-seen order and the two declared names (lexical only)."""
    quotes = [match.group(1) for match in _QUOTE.finditer(text)]
    if len(quotes) < 8:
        raise ValueError("missing declared lexical inventory")
    names = (quotes[0], quotes[1])
    if names[0] == names[1]:
        raise ValueError("declared names must be distinct")
    labels = tuple(dict.fromkeys(value for value in quotes if value not in names))
    if len(labels) != 6:
        raise ValueError("expected two names and six distinct entity labels")
    return labels, names


def answer_schema(names) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["action", "name"],
            "properties": {"action": {"enum": ["answer", "clarify"]},
                           "name": {"enum": [*names, None]}}}


def meaning_schema(labels, names) -> dict:
    label = {"enum": list(labels)}
    return {
        "type": "object", "additionalProperties": False,
        "required": ["names", "owns", "anchor", "hops", "focus"],
        "properties": {
            "names": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["label", "name"],
                "properties": {"label": label, "name": {"enum": list(names)}}}},
            "owns": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["owner", "owned"],
                "properties": {"owner": label, "owned": label}}},
            "anchor": label,
            "hops": {"enum": [0, 1, 2, 3]},
            "focus": {"enum": [*labels, None]},
        },
    }


def _variant(kind: str, **fields) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["type", *fields],
            "properties": {"type": {"enum": [kind]}, **fields}}


def sentence_schema(labels, names) -> dict:
    """One line's meaning as a typed choice. Symbols are limited to the line's quoted values.

    A kind is offered only when the line quotes enough values to fill it: an
    ownership needs two labels, a name needs a label and a name, a starting
    point or a limit needs a label. This is arity checking, not reading: which
    kind applies and which label plays which role is still the model's call.
    """
    label, name = {"enum": list(labels)}, {"enum": list(names)}
    variants = [_variant("other"), _variant("hops", hops={"enum": [0, 1, 2, 3]})]
    if labels:
        variants += [_variant("anchor", label=label), _variant("focus", label=label)]
    if labels and names:
        variants.append(_variant("name", label=label, name=name))
    if len(labels) >= 2:
        variants.append(_variant("owns", owner=label, owned=label))
    return {"anyOf": variants}


def sentence_lines(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.strip()]


def _body(condition: str, user: str, schema: dict | None) -> dict:
    body = {
        "messages": [{"role": "system", "content": SYSTEM[condition]},
                     {"role": "user", "content": user}],
        "temperature": 0, "seed": 0, "max_tokens": MAX_TOKENS[condition],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": condition, "strict": True, "schema": schema}}
    return body


def request_body(condition: str, text: str) -> dict:
    """One OpenAI-compatible chat request for a whole question. Only the text enters."""
    if condition not in ("direct", "reasoned", "hybrid"):
        raise ValueError(f"not a whole-question condition: {condition}")
    labels, names = inventory(text)
    schema = {"direct": answer_schema(names), "hybrid": meaning_schema(labels, names),
              "reasoned": None}[condition]
    return _body(condition, text, schema)


def sentence_bodies(text: str) -> list[dict]:
    """One request per line of the question, in order. Each sees only its own line."""
    labels, names = inventory(text)
    bodies = []
    for line in sentence_lines(text):
        quoted = [match.group(1) for match in _QUOTE.finditer(line)]
        bodies.append(_body("hybrid_sentence", line, sentence_schema(
            [value for value in dict.fromkeys(quoted) if value in labels],
            [value for value in dict.fromkeys(quoted) if value in names])))
    return bodies


__all__ = ["CONDITIONS", "MAX_TOKENS", "SYSTEM", "answer_schema", "inventory", "meaning_schema",
           "request_body", "sentence_bodies", "sentence_lines", "sentence_schema"]
