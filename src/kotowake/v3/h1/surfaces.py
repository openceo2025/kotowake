"""S1: the same world and question in other words than the R2 template.

Ownership is stated from either side, name facts come in two shapes, and name
and ownership facts are interleaved in random order. The first two quoted
values are the two names, as in R2, so the quoted inventory can be read the
same way. Every template states exactly one fact; none needs another sentence
to be understood.
"""

from __future__ import annotations

import random


NAME_TEMPLATES = (
    "『{label}』と呼ばれる個体は、『{name}』という名前です。",
    "『{name}』というのが、『{label}』と呼ばれる個体の名前です。",
)
# In every template {owner} owns {owned}.
OWNERSHIP_TEMPLATES = (
    "『{owner}』と呼ばれる個体は、『{owned}』と呼ばれる個体の持ち主です。",
    "『{owned}』と呼ばれる個体は、『{owner}』と呼ばれる個体のものです。",
    "『{owned}』と呼ばれる個体を持っているのは、『{owner}』と呼ばれる個体です。",
)
HEADER = ("架空の個体についての記録です。これで全部です。名前は『{first}』か『{second}』のどちらかです。"
          "持ち主の関係は、下に書いたものしかありません。")
ANCHOR = "出発点は、『{label}』と呼ばれる個体です。"
HOPS = ("出発点から、持ち主から持ち物へ向かう関係をちょうど{hops}回たどった先にいる個体のうち、一つを指しています。"
        "0回なら出発点そのものです。")
FOCUS = "ただし、指しているのは『{label}』と呼ばれる個体だけとします。"
QUESTION = "指している個体の名前は何ですか。記録からは名前が一つに決まらないなら、確認が必要です。"


def render_s1(world: dict, query: dict, rng: random.Random) -> str:
    labels = {entity["id"]: entity["label"] for entity in world["entities"]}
    facts = [rng.choice(NAME_TEMPLATES).format(label=entity["label"], name=entity["name"])
             for entity in world["entities"]]
    facts += [rng.choice(OWNERSHIP_TEMPLATES).format(owner=labels[owner], owned=labels[owned])
              for owner, owned in world["edges"]]
    rng.shuffle(facts)
    first, second = world["name_domain"]
    lines = [HEADER.format(first=first, second=second)] + [f"・{fact}" for fact in facts]
    lines += [ANCHOR.format(label=labels[query["anchor"]]), HOPS.format(hops=query["hops"])]
    if query["focus"] is not None:
        lines.append(FOCUS.format(label=labels[query["focus"]]))
    lines.append(QUESTION)
    return "\n".join(lines)


__all__ = ["NAME_TEMPLATES", "OWNERSHIP_TEMPLATES", "render_s1"]
