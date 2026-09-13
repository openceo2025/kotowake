"""Fail-closed R2 generation audits. All inputs are newly generated worlds."""
from collections import Counter, defaultdict
import unicodedata

from .generate import fingerprint
from .world_reference import evaluate_world


def gold(world, query):
    answer = evaluate_world(world, query)
    return {"accepted_refs": list(answer.refs), "answer_sort": "name", "names": list(answer.names),
            "probabilities": [[p.numerator, p.denominator] for p in answer.probabilities],
            "needs_clarification": answer.needs_clarification}


def validate_world(world):
    entities, edges, names = world["entities"], world["edges"], world["name_domain"]
    ids = {e["id"] for e in entities}
    if len(entities) != 6 or len(ids) != 6 or len({e["label"] for e in entities}) != 6:
        raise ValueError("world requires six distinct IDs and labels")
    if len(names) != 2 or len(set(names)) != 2 or any(e["name"] not in names for e in entities):
        raise ValueError("invalid name domain")
    if (len(edges) != 5 or any(type(e) is not list or len(e) != 2 for e in edges)
            or len({tuple(e) for e in edges}) != 5):
        raise ValueError("world requires five distinct edges")
    if any(a not in ids or b not in ids or a == b for a, b in edges):
        raise ValueError("invalid edge endpoints")
    pending = set(ids)
    while pending:
        roots = {v for v in pending if not any(b == v and a in pending for a, b in edges)}
        if not roots:
            raise ValueError("world must be a DAG")
        pending -= roots


def audit_rows(rows):
    by_split = defaultdict(Counter)
    seen = {key: {} for key in ("row_id", "root_id", "family_id", "input")}
    families = defaultdict(list)
    for row in rows:
        validate_world(row["world"])
        split = row["split"]
        if split not in ("train", "dev_tune", "dev_eval"):
            raise ValueError("unknown split")
        actual_family = fingerprint(row["world"])
        if row["family_id"] != actual_family or row["root_id"] != actual_family:
            raise ValueError("family/root identity mismatch")
        norm = " ".join(unicodedata.normalize("NFKC", row["text"]).split())
        for key in seen:
            value = norm if key == "input" else row[key]
            if value in seen[key] and (seen[key][value] != split or key == "row_id"):
                raise ValueError(f"duplicate or cross-split {key}")
            seen[key][value] = split
        expected = gold(row["world"], row["query"])
        if "gold" in row and row["gold"] != expected:
            raise ValueError("world gold mismatch")
        inventory = row["proposal_refs"]
        if len(inventory) != 6 or set(inventory) != {e["id"] for e in row["world"]["entities"]}:
            raise ValueError("invalid diagnostic proposal inventory")
        refs = expected["accepted_refs"]
        by_split[split]["rows"] += 1
        by_split[split]["identifiable"] += len(refs) == 1
        by_split[split]["proper_subset_signal"] += 0 < len(refs) < len(inventory)
        by_split[split]["ambiguous_same_answer"] += len(refs) > 1 and len(expected["names"]) == 1
        by_split[split]["needs_clarification"] += expected["needs_clarification"]
        by_split[split][f"depth_{row['query']['hops']}"] += 1
        if len(row["text"].encode("utf-8")) + 2 > 2048:
            raise ValueError("input exceeds fixed byte budget including BOS/EOS")
        families[actual_family].append(row)
    required_counts = {"train": (480, 40), "dev_tune": (96, 8), "dev_eval": (192, 16)}
    if len(rows) != 768 or len(families) != 64:
        raise ValueError("incorrect independent family/row count")
    invariances = ("fact_order", "source_replay", "renamed", "irrelevant_name")
    for family_rows in families.values():
        variants = {r["variant"]: r for r in family_rows}
        if len(variants) != 12 or len(family_rows) != 12:
            raise ValueError("family must have 12 distinct variants")
        def target(v):
            r = variants[v]
            return gold(r["world"], r["query"])
        baseline = target("ambiguous_different_answers")
        if not baseline["needs_clarification"] or target("ambiguous_same_answer")["needs_clarification"]:
            raise ValueError("ambiguity contrast missing")
        if target("context_a")["names"] == target("context_b")["names"]:
            raise ValueError("context does not change answer")
        if target("context_a")["names"] == target("name_intervention")["names"]:
            raise ValueError("name intervention has no effect")
        for variant in invariances:
            if target(variant) != baseline:
                raise ValueError(f"invariance failed: {variant}")
    for split, (row_count, family_count) in required_counts.items():
        actual = by_split[split]
        actual["families"] = len({r["family_id"] for r in rows if r["split"] == split})
        if actual["rows"] != row_count or actual["families"] != family_count:
            raise ValueError("split size mismatch")
        if any(actual[k] == 0 for k in ("identifiable", "proper_subset_signal", "ambiguous_same_answer", "needs_clarification")):
            raise ValueError("split missing a required semantic stratum")
    return {"schema": "r2-audit.1", "rows": len(rows), "families": len(families),
            "cross_split_overlap": {k: 0 for k in seen}, "by_split": dict(by_split),
            "max_input_bytes_with_special_tokens": max(len(r["text"].encode()) + 2 for r in rows),
            "contrast_families_checked": len(families), "invariance_pairs_checked": len(families) * 4,
            "warning": "controlled pilot; 16 evaluation families, not 192 independent samples"}
