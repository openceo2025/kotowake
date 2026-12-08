"""Surfaces for H1-B, each line paired with the fact it states.

``s1_lines`` reproduces H1's ``render_s1`` text exactly (a test pins this) and
records which fact each line states. ``s2_lines`` is new for H1-B and no prompt
was tuned on it: individuals are written as a bare quoted label, ownership is
stated four ways (passive, from the owner, from the owned thing, "among the
belongings"), a step count of zero is said without a number, and one template
writes the count in kanji numerals.

Facts are keys: ("name", label, name), ("owns", owner, owned), ("anchor", label),
("hops", k), ("focus", label) and ("other",) for a line that states none.
"""

from __future__ import annotations

import random

from ..h1 import surfaces as h1_surfaces


OTHER = ("other",)

S2_HEADER = ("以下は、いくつかの個体について分かっていることの全部です。"
             "名前として使われているのは『{first}』と『{second}』だけです。"
             "持ち物のつながりは、ここに書いたものがすべてです。")
S2_NAME = (
    "『{label}』の名は『{name}』です。",
    "『{name}』と名付けられているのは『{label}』です。",
    "『{label}』は、『{name}』という名で呼ばれています。",
)
# In every template {owner} owns {owned}.
S2_OWNERSHIP = (
    "『{owned}』は『{owner}』に所有されています。",
    "『{owner}』は『{owned}』を持っています。",
    "『{owned}』の持ち主は『{owner}』です。",
    "『{owner}』の持ち物の中に『{owned}』があります。",
)
S2_ANCHOR = ("たどり始める個体は『{label}』です。", "スタートは『{label}』とします。")
S2_HOPS_DIGITS = ("そこから、持ち主から持ち物の方向へ、つながりを{hops}回進んだ先の個体を考えます。"
                  "0回なら、たどり始めた個体そのものです。")
S2_HOPS_ZERO = "つながりは一度もたどらず、たどり始めた個体そのものを考えます。"
S2_HOPS_KANJI = "持ち主から持ち物へ、つながりを{kanji}回たどった先の個体を考えます。"
KANJI = {1: "一", 2: "二", 3: "三"}
S2_FOCUS = ("その中でも、『{label}』のことだけを考えます。", "対象は『{label}』に絞ります。")
S2_QUESTION = "考えている個体の名前を答えてください。記録から名前が一つに決まらないときは、確認してください。"


def s1_lines(world: dict, query: dict, rng: random.Random) -> list[tuple[str, tuple]]:
    """H1's S1 text, line by line, with the fact each line states."""
    labels = {entity["id"]: entity["label"] for entity in world["entities"]}
    facts = [(rng.choice(h1_surfaces.NAME_TEMPLATES).format(label=entity["label"], name=entity["name"]),
              ("name", entity["label"], entity["name"])) for entity in world["entities"]]
    facts += [(rng.choice(h1_surfaces.OWNERSHIP_TEMPLATES).format(owner=labels[owner], owned=labels[owned]),
               ("owns", labels[owner], labels[owned])) for owner, owned in world["edges"]]
    rng.shuffle(facts)
    first, second = world["name_domain"]
    lines = [(h1_surfaces.HEADER.format(first=first, second=second), OTHER)]
    lines += [(f"・{text}", fact) for text, fact in facts]
    anchor = labels[query["anchor"]]
    lines.append((h1_surfaces.ANCHOR.format(label=anchor), ("anchor", anchor)))
    lines.append((h1_surfaces.HOPS.format(hops=query["hops"]), ("hops", query["hops"])))
    if query["focus"] is not None:
        focus = labels[query["focus"]]
        lines.append((h1_surfaces.FOCUS.format(label=focus), ("focus", focus)))
    lines.append((h1_surfaces.QUESTION, OTHER))
    return lines


def _s2_hops(hops: int, rng: random.Random) -> str:
    if rng.random() < .5:
        return S2_HOPS_DIGITS.format(hops=hops)
    return S2_HOPS_ZERO if hops == 0 else S2_HOPS_KANJI.format(kanji=KANJI[hops])


def s2_lines(world: dict, query: dict, rng: random.Random) -> list[tuple[str, tuple]]:
    """New wording, never shown to any prompt during tuning."""
    labels = {entity["id"]: entity["label"] for entity in world["entities"]}
    facts = [(rng.choice(S2_NAME).format(label=entity["label"], name=entity["name"]),
              ("name", entity["label"], entity["name"])) for entity in world["entities"]]
    facts += [(rng.choice(S2_OWNERSHIP).format(owner=labels[owner], owned=labels[owned]),
               ("owns", labels[owner], labels[owned])) for owner, owned in world["edges"]]
    rng.shuffle(facts)
    first, second = world["name_domain"]
    lines = [(S2_HEADER.format(first=first, second=second), OTHER)] + facts
    anchor = labels[query["anchor"]]
    lines.append((rng.choice(S2_ANCHOR).format(label=anchor), ("anchor", anchor)))
    lines.append((_s2_hops(query["hops"], rng), ("hops", query["hops"])))
    if query["focus"] is not None:
        focus = labels[query["focus"]]
        lines.append((rng.choice(S2_FOCUS).format(label=focus), ("focus", focus)))
    lines.append((S2_QUESTION, OTHER))
    return lines


RENDERERS = {"S1": s1_lines, "S2": s2_lines}

__all__ = ["OTHER", "RENDERERS", "S2_NAME", "S2_OWNERSHIP", "s1_lines", "s2_lines"]
