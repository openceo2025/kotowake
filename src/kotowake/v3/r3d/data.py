"""Authenticated development-only contrast quartets; no GPU imports."""
from hashlib import sha256
import json
import random

from ..r3b.auth import authenticate, MANIFEST
from ..research_data.generate import render
from ..research_data.seal import write_new


def payload(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def save(path, value):
    write_new(path, payload(value))
    return sha256(path.read_bytes()).hexdigest()


def quartet(source):
    q = source["query"]
    if source["variant"] != "depth" or q["hops"] != 3 or q["focus"] is not None:
        raise ValueError("not a depth-three source")
    original = source["text"]
    if original.count("ちょうど3回") != 1:
        raise ValueError("nonunique explicit depth")
    result = []
    frontier = {q["anchor"]}
    for depth in range(4):
        if not frontier:
            raise ValueError("empty reachability")
        query = dict(q, hops=depth)
        text = render(source["world"], query, **source["render_options"])
        if text != original.replace("ちょうど3回", f"ちょうど{depth}回"):
            raise ValueError("derived text changes more than the explicit digit")
        # Validate runtime text contract without sending gold to the encoder.
        encode(text)
        result.append({"row_id": source["row_id"] + f".r3d-{depth}",
                       "source_row_id": source["row_id"], "family_id": source["family_id"],
                       "split": source["split"], "text": text, "depth": depth})
        frontier = {b for a, b in source["world"]["edges"] if a in frontier}
    return result


def encode(text):
    """Return bytes and public whole-question span, never semantic labels."""
    if type(text) is not str:
        raise TypeError("input must be text only")
    raw = text.encode("utf-8")
    if len(raw) + 2 > 2048:
        raise ValueError("input exceeds 2048 tokens; no truncation")
    starts, cursor = [], 0
    for line in text.splitlines(keepends=True):
        if line.startswith("起点は"):
            starts.append(cursor)
        cursor += len(line.encode("utf-8"))
    if len(starts) != 1:
        raise ValueError("question marker must occur at exactly one line start")
    return (257, *raw, 258), (1 + starts[0], 1 + len(raw))


def derive(root):
    source, _ = authenticate(root)
    result = {}
    families = {}
    for split, expected in (("train", 17), ("dev_tune", 5)):
        selected = sorted((r for r in source[split] if r["variant"] == "depth"
                           and r["query"]["hops"] == 3 and r["query"]["focus"] is None),
                          key=lambda r: r["family_id"])
        families[split] = {r["family_id"] for r in selected}
        if len(selected) != expected or len(families[split]) != expected:
            raise ValueError("source family/count mismatch")
        result[split] = [row for source_row in selected for row in quartet(source_row)]
    if families["train"] & families["dev_tune"]:
        raise ValueError("family overlap")
    normalize = lambda t: " ".join(t.split())
    if {normalize(r["text"]) for r in result["train"]} & {normalize(r["text"]) for r in result["dev_tune"]}:
        raise ValueError("input overlap")
    return result


def prepare(root):
    rows = derive(root)
    folder = root / "data/v3/r3d/corpus-1"
    commitments = {s: save(folder / f"{s}.json", values) for s, values in rows.items()}
    save(folder / "manifest.json", {"schema": "r3d-corpus.1", "r2_manifest_sha256": MANIFEST,
         "splits": {s: {"sha256": commitments[s], "rows": len(v),
                        "families": len({r['family_id'] for r in v})} for s, v in rows.items()},
         "scope": "derived development diagnostic, not new holdout"})
    return rows


def schedule(seed, updates=2000, families=17):
    rng = random.Random(10000 + seed)
    return [[4*f + d for f in rng.sample(range(families), 2) for d in range(4)]
            for _ in range(updates)]
