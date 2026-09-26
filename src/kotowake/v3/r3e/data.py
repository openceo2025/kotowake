"""Fixed contrast corpus and text-only candidate/span boundary."""
from hashlib import sha256
from itertools import combinations
import json
import random
import re

from ..research_data.seal import write_new

WORDS = {
    "train": ("アオ", "イワ", "ウメ", "エダ", "オカ", "カゼ", "キツネ", "クモ"),
    "dev_tune": ("サクラ", "シオ", "スナ", "セミ", "ソラ", "タケ", "ツキ", "トリ"),
}


def payload(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def save(path, value):
    write_new(path, payload(value))


def candidates(text):
    """Only quotations, never particles, labels or gold, determine pointers."""
    if not isinstance(text, str) or "\n" in text or "\r" in text:
        raise ValueError("one fact text required")
    matches = list(re.finditer(r"『([^『』]+)』", text))
    if len(matches) != 2 or text.count("『") != 2 or text.count("』") != 2:
        raise ValueError("exactly two nonempty quotations required")
    mentions = sorted((m.group(1), m.start(1), m.end(1)) for m in matches)
    if mentions[0][0] == mentions[1][0]:
        raise ValueError("two distinct strings required")
    tokens = [257, *text.encode("utf-8"), 258]
    if len(tokens) > 2048:
        raise ValueError("input exceeds 2048 tokens")
    spans = [(1 + len(text[:start].encode()), 1 + len(text[:end].encode()))
             for _, start, end in mentions]
    a, b = (m[0] for m in mentions)
    return tokens, spans, [(p, x, y) for p in ("Name", "Owns") for x, y in ((a, b), (b, a))]


def corpus(split):
    rows = []
    for a, b in combinations(sorted(WORDS[split]), 2):
        ma, mb = f"識別呼称『{a}』の個体", f"識別呼称『{b}』の個体"
        texts = [f"{ma}の名前は『{b}』です。", f"『{b}』は{ma}の名前です。",
                 f"{mb}の名前は『{a}』です。", f"『{a}』は{mb}の名前です。",
                 f"{ma}が、{mb}を所有しています。", f"{mb}を、{ma}が所有しています。",
                 f"{mb}が、{ma}を所有しています。", f"{ma}を、{mb}が所有しています。"]
        group = a + "/" + b
        for variant, text in enumerate(texts):
            gold_index = variant // 2
            gold = candidates(text)[2][gold_index]
            rows.append({"row_id": f"{split}:{group}:{variant}", "split": split,
                         "group": group, "variant": variant, "text": text,
                         "gold": list(gold), "gold_index": gold_index})
    return rows


def prepare(root):
    from ..r3b.auth import authenticate
    authenticate(root)  # existing source and authorized R2 train/tune only
    rows = {split: corpus(split) for split in WORDS}
    output = root / "data/v3/r3e/corpus-1"
    entries = {}
    for split, values in rows.items():
        save(output / f"{split}.json", values)
        entries[split] = {"sha256": sha256(payload(values)).hexdigest(), "rows": len(values), "groups": 28}
    save(output / "manifest.json", {"contract": "r3e-local-facts.1", "splits": entries,
                                    "shared_templates": True, "lexical_overlap": 0,
                                    "independent_world_claim": False})
    return rows


def schedule(rows, seed):
    groups = sorted({r["group"] for r in rows})
    if len(groups) != 28 or len(rows) != 224:
        raise ValueError("expected 28 groups / 224 rows")
    indices = {g: [i for i, r in enumerate(rows) if r["group"] == g] for g in groups}
    if any(len(v) != 8 for v in indices.values()):
        raise ValueError("eight contrasts per group required")
    rng = random.Random(10000 + seed)
    return [[i for g in rng.sample(groups, 2) for i in indices[g]] for _ in range(2000)]
