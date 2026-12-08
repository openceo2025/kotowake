"""Two readings of one line.

V1 is H1's per-line rewrite, unchanged: the request bodies come from
``h1.prompts.sentence_bodies``. V2 shows the same line with a list of
restatements built mechanically from the values the line quotes, written in a
bracket notation that matches none of the surfaces, and asks for the one that
says the same thing. Options are shuffled per line by a hash of the line, so
the true reading has no fixed position.

Both readings are reduced to the same fact keys (see ``surfaces``).

Version history. "a" constrained the reply with ``response_format`` (JSON schema).
On the development set gemma-4-E4B then opened a thinking channel on about 7% of
lines, spent the token cap there and returned no answer: llama-server applies a
schema lazily for chat formats that can reason. "b" keeps the same wording and
options and sends the same constraint as a raw GBNF ``grammar``, which binds from
the first token, so the reply is always the bare choice. V1 never showed this
(no thinking in any of H1's 3,100 per-line replies) and is left unchanged.

"c" sends the same requests as "b". On the development set every V2 ownership
error came with the wrong option listed first (158/158 right when the true one
came first), a position effect rather than a reading. So where V2's answer
differs from V1's, "c" asks V2 once more with the options in reverse order and
keeps V2's reading only if the same answer comes back.
"""

from __future__ import annotations

from hashlib import sha256
import json
import random
import re


QUOTE = re.compile("『([^『』]+)』")
V2_MAX_TOKENS = 64
V2_SYSTEM = {
    "a": (
        "次の文が述べている内容を、選択肢の中から一つだけ選んでください。文の語順ではなく、意味で選んでください。\n"
        "選択肢は次の記号で書いてあります。\n"
        "【名前】『X』＝『N』: 個体Xの名前がNである。\n"
        "【所有】持ち主『X』→持ち物『Y』: XがYを持っている。言いかえると、YはXのものである。\n"
        "【起点】『X』: 質問で、数え始める元の個体（起点）がXである。\n"
        "【回数】k回: 質問で、起点から持ち主から持ち物の向きに進む回数がkである。\n"
        "【限定】『X』: 質問が指す個体を、Xという一つの個体に限る。\n"
        "【なし】: 上のどれも述べていない（前置き、名前の候補の説明、最後の問いかけなど）。"),
}
V2_SYSTEM["b"] = V2_SYSTEM["a"]
V2_SYSTEM["c"] = V2_SYSTEM["a"]
V2_GRAMMAR = {"a": "json_schema", "b": "gbnf", "c": "gbnf"}
# "c" sends exactly what "b" sends. Where its answer differs from V1, the line is asked
# again with the option order reversed; only an answer that survives the reversal counts.
V2_RECHECK = {"a": False, "b": False, "c": True}
V2_VERSIONS = tuple(V2_SYSTEM)


def swapped(keys: list[tuple]) -> list[tuple]:
    """The same options in reverse order, 【なし】 still last."""
    return list(reversed(keys[:-1])) + keys[-1:]


def fact_from_json(value) -> tuple | None:
    """V1's JSON object as a fact key; None when it is not a well-formed reading."""
    if type(value) is not dict:
        return None
    kind = value.get("type")
    fields = {"name": ("label", "name"), "owns": ("owner", "owned"), "anchor": ("label",),
              "focus": ("label",), "hops": ("hops",), "other": ()}.get(kind)
    if fields is None or any(value.get(field) is None for field in fields):
        return None
    return (kind, *(value[field] for field in fields))


def option_text(key: tuple) -> str:
    kind = key[0]
    if kind == "owns":
        return f"【所有】持ち主『{key[1]}』→持ち物『{key[2]}』"
    if kind == "name":
        return f"【名前】『{key[1]}』＝『{key[2]}』"
    if kind == "anchor":
        return f"【起点】『{key[1]}』"
    if kind == "focus":
        return f"【限定】『{key[1]}』"
    if kind == "hops":
        return f"【回数】{key[1]}回"
    return "【なし】"


def plain_text(key: tuple) -> str:
    """The same reading in plain Japanese, for questions put to the user."""
    kind = key[0]
    if kind == "owns":
        return f"『{key[1]}』が『{key[2]}』を持っている"
    if kind == "name":
        return f"『{key[1]}』の名前が『{key[2]}』"
    if kind == "anchor":
        return f"たどり始めるのが『{key[1]}』"
    if kind == "focus":
        return f"指す個体を『{key[1]}』に限る"
    if kind == "hops":
        return f"たどる回数が{key[1]}回"
    return "どの事実も述べていない"


def v2_options(line: str, labels, names) -> list[tuple]:
    """Every reading the line's quoted values allow, shuffled per line, with 【なし】 last."""
    quoted = list(dict.fromkeys(QUOTE.findall(line)))
    line_labels = [value for value in quoted if value in labels]
    line_names = [value for value in quoted if value in names]
    keys = [("owns", a, b) for a in line_labels for b in line_labels if a != b]
    keys += [("name", a, n) for a in line_labels for n in line_names]
    keys += [("anchor", a) for a in line_labels] + [("focus", a) for a in line_labels]
    keys += [("hops", k) for k in range(4)]
    seed = int.from_bytes(sha256(line.encode("utf-8")).digest()[:8], "big")
    random.Random(seed).shuffle(keys)
    return keys + [("other",)]


def v2_body(line: str, keys: list[tuple], version: str) -> dict:
    """One request: the line and its options. Only the line's own text enters."""
    texts = [option_text(key) for key in keys]
    if len(set(texts)) != len(texts):
        raise ValueError("options must be distinct")
    user = "文: " + line + "\n選択肢:\n" + "\n".join(texts)
    body = {
        "messages": [{"role": "system", "content": V2_SYSTEM[version]},
                     {"role": "user", "content": user}],
        "temperature": 0, "seed": 0, "max_tokens": V2_MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if V2_GRAMMAR[version] == "gbnf":
        body["grammar"] = choice_grammar(texts)
    else:
        schema = {"type": "object", "additionalProperties": False, "required": ["choice"],
                  "properties": {"choice": {"enum": texts}}}
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "view2", "strict": True, "schema": schema}}
    return body


def _gbnf_literal(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def choice_grammar(texts: list[str]) -> str:
    """GBNF for exactly {"choice": "<one option>"}; it binds from the first generated token."""
    alternatives = " | ".join(_gbnf_literal(text) for text in texts)
    return 'root ::= "{\\"choice\\": \\"" ( ' + alternatives + ' ) "\\"}"'


def _content(record: dict) -> str | None:
    if record.get("status") != 200:
        return None
    try:
        content = record["body"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if type(content) is str else None


def _json(text: str | None):
    if text is None:
        return None
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


def v1_reading(record: dict) -> tuple | None:
    return fact_from_json(_json(_content(record)))


def v2_reading(record: dict, keys: list[tuple]) -> tuple | None:
    value = _json(_content(record))
    if type(value) is not dict or type(value.get("choice")) is not str:
        return None
    by_text = {option_text(key): key for key in keys}
    return by_text.get(value["choice"])


__all__ = ["V2_GRAMMAR", "V2_RECHECK", "V2_SYSTEM", "V2_VERSIONS", "choice_grammar", "fact_from_json",
           "option_text", "plain_text", "swapped",
           "v1_reading", "v2_body", "v2_options", "v2_reading"]
