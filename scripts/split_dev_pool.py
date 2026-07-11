"""Split dev pool into dev-tune and dev-eval with stratified sampling.

dev-tune: for prompt/rule/dictionary iteration (~70%)
dev-eval: held-out measurement (~30%), SAME freeze discipline as frozen test

Usage:
  python3 scripts/split_dev_pool.py
  # → examples/v2_dev_tune.jsonl + examples/v2_dev_eval.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kotowake.v2.dataset import V2Example, load_jsonl

INPUT = Path("examples/v2_dev_pool.jsonl")
OUTPUT_TUNE = Path("examples/v2_dev_tune.jsonl")
OUTPUT_EVAL = Path("examples/v2_dev_eval.jsonl")
EVAL_FRACTION = 0.30  # 30% to dev-eval
SEED = 42


def main() -> int:
    examples = load_jsonl(INPUT)
    print(f"Loaded {len(examples)} examples from {INPUT}")

    # Stratify by capability level
    by_level: dict[str, list[V2Example]] = defaultdict(list)
    for ex in examples:
        cap = ex.metadata.get("capability", "?")
        by_level[cap].append(ex)

    print("Level distribution:")
    for cap in sorted(by_level):
        print(f"  {cap}: {len(by_level[cap])}")

    # Split each level, maintaining ratio
    import random
    rng = random.Random(SEED)

    tune: list[V2Example] = []
    evals: list[V2Example] = []

    for cap in sorted(by_level):
        pool = list(by_level[cap])
        rng.shuffle(pool)
        n_eval = max(1, round(len(pool) * EVAL_FRACTION))  # at least 1 per level
        evals.extend(pool[:n_eval])
        tune.extend(pool[n_eval:])

    # Verify zero ID overlap
    tune_ids = {e.example_id for e in tune}
    eval_ids = {e.example_id for e in evals}
    overlap = tune_ids & eval_ids
    if overlap:
        print(f"ERROR: {len(overlap)} IDs overlap between tune and eval!")
        return 1

    print(f"\nSplit: dev-tune={len(tune)}, dev-eval={len(evals)}")
    print(f"ID overlap: {len(overlap)} (should be 0)")

    # Verify eval level distribution
    eval_by_level = defaultdict(int)
    for e in evals:
        eval_by_level[e.metadata.get("capability", "?")] += 1
    print("\ndev-eval level distribution:")
    for cap in sorted(eval_by_level):
        pct = eval_by_level[cap] / len(evals) * 100
        print(f"  {cap}: {eval_by_level[cap]} ({pct:.1f}%)")

    # Also verify no overlap with frozen test
    frozen = load_jsonl("examples/v2_eval_phaseA.jsonl")
    frozen_inputs = {e.input for e in frozen}
    frozen_ids = {e.example_id for e in frozen}

    tune_overlap_input = [e for e in tune if e.input in frozen_inputs]
    eval_overlap_input = [e for e in evals if e.input in frozen_inputs]
    tune_overlap_id = tune_ids & frozen_ids
    eval_overlap_id = eval_ids & frozen_ids

    if tune_overlap_input or eval_overlap_input:
        print(f"ERROR: Input overlap with frozen test! tune={len(tune_overlap_input)}, eval={len(eval_overlap_input)}")
        return 1
    if tune_overlap_id or eval_overlap_id:
        print(f"ERROR: ID overlap with frozen test! tune={len(tune_overlap_id)}, eval={len(eval_overlap_id)}")
        return 1
    print("Frozen test overlap check: PASS")

    # Write outputs
    def _write(exs: list[V2Example], path: Path) -> int:
        written = 0
        with path.open("w", encoding="utf-8") as f:
            for ex in exs:
                record: dict[str, Any] = {
                    "id": ex.example_id,
                    "input": ex.input,
                    "target_jir": ex.target_jir,
                    "metadata": ex.metadata,
                }
                if ex.logic_result:
                    record["logic_result"] = ex.logic_result.to_jsonable()
                if ex.answer:
                    record["answer"] = ex.answer
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
        return written

    n_tune = _write(tune, OUTPUT_TUNE)
    n_eval = _write(evals, OUTPUT_EVAL)
    print(f"\nWritten: {n_tune} → {OUTPUT_TUNE}")
    print(f"Written: {n_eval} → {OUTPUT_EVAL}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
