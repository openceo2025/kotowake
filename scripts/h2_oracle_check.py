"""Does the H2 solver reproduce JFLD's labels from the gold formulas? (validation only)

Reads the local validation parquet files, never the external test. For each row,
parses the gold fact and hypothesis formulas, decides PROVED / DISPROVED /
UNKNOWN with ``kotowake.v3.h2.solver`` and compares with ``world_assump_label``.
This checks the logic core, not reading: the formulas are the dataset's own.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import pyarrow.parquet as pq

from kotowake.v2.fld.adapter import normalize_jfld_label, split_formula_facts
from kotowake.v2.fld.formula import FormulaParseError, parse_formula
from kotowake.v3.h2.solver import Unsupported, decide


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["D1_minus", "D1", "D3", "D8"])
    parser.add_argument("--limit", type=int, default=None, help="first N rows per config")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = {"split": "validation", "configs": {}}
    for config in args.configs:
        rows = pq.read_table(root / "data/benchmarks/jfld/files" / config / "validation-00000-of-00001.parquet",
                             columns=["facts_formula", "hypothesis_formula", "world_assump_label"]).to_pylist()
        if args.limit:
            rows = rows[:args.limit]
        outcome, confusion, examples = Counter(), Counter(), []
        started = time.monotonic()
        for index, row in enumerate(rows):
            gold = normalize_jfld_label(row["world_assump_label"])
            try:
                facts = [parse_formula(text) for _, text in split_formula_facts(row["facts_formula"])]
                hypothesis = parse_formula(row["hypothesis_formula"])
            except FormulaParseError:
                outcome["parse_error"] += 1
                continue
            try:
                label = decide(facts, hypothesis)
            except Unsupported as error:
                outcome["unsupported"] += 1
                continue
            outcome["agree" if label == gold else "disagree"] += 1
            confusion[f"{gold}->{label}"] += 1
            if label != gold and len(examples) < 5:
                examples.append({"row": index, "gold": gold, "solver": label,
                                 "facts": row["facts_formula"], "hypothesis": row["hypothesis_formula"]})
        seconds = time.monotonic() - started
        decided = outcome["agree"] + outcome["disagree"]
        report["configs"][config] = {"rows": len(rows), **outcome, "seconds": round(seconds, 1),
                                     "agreement_of_decided": outcome["agree"] / decided if decided else None,
                                     "confusion": dict(sorted(confusion.items())), "disagreements": examples}
        print(config, dict(outcome), f"{seconds:.1f}s", dict(sorted(confusion.items())), flush=True)
    if args.output:
        out = root / args.output
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
