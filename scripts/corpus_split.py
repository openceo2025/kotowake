"""Thin CLI: 元例データセットを意味族単位で split に割り当てる（P4-090C）。

    python3 scripts/corpus_split.py --output data/corpus/splits.json

パラフレーズ生成は **この割り当てを固定してから** 行うこと。
生成後に割り直すと、変種が split をまたいでリークする。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.corpus.splits import (
    DEV_EVAL,
    DEV_TUNE,
    TRAIN,
    GroupItem,
    assign_splits,
    check_overlap,
)


def load_items(paths: list[str]) -> list[GroupItem]:
    items: list[GroupItem] = []
    seen: set[str] = set()
    for path in paths:
        source = Path(path)
        if not source.exists():
            print(f"skip (missing): {path}")
            continue
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            example_id = str(row.get("id", ""))
            if not example_id or example_id in seen:
                continue
            seen.add(example_id)
            metadata = row.get("metadata", {})
            items.append(
                GroupItem(
                    example_id=example_id,
                    root_example_id=str(metadata.get("root_example_id", "")) or example_id,
                    ast_family_id=ast_family_id(str(row.get("target_jir", ""))),
                    input_text=str(row.get("input", "")),
                    capability=str(metadata.get("capability", "")),
                )
            )
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="Group-aware split assignment")
    ap.add_argument(
        "--source",
        action="append",
        default=["examples/v2_dev_tune.jsonl", "examples/v2_dev_pool_v2.jsonl"],
        help="分割対象の元例データセット（repeatable）",
    )
    ap.add_argument(
        "--frozen",
        default="examples/v2_eval_phaseA.jsonl",
        help="凍結評価セット。読み取り専用で、重なり検査にのみ使う。",
    )
    ap.add_argument("--output", default="data/corpus/splits.json")
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--dev-tune-ratio", type=float, default=0.15)
    ap.add_argument("--dev-eval-ratio", type=float, default=0.15)
    args = ap.parse_args()

    items = load_items(args.source)
    print(f"loaded {len(items)} examples")

    unresolved = sum(1 for i in items if not i.ast_family_id)
    if unresolved:
        print(f"warning: {unresolved} examples have no resolvable ast_family_id")

    assignment = assign_splits(
        items,
        ratios={
            TRAIN: args.train_ratio,
            DEV_TUNE: args.dev_tune_ratio,
            DEV_EVAL: args.dev_eval_ratio,
        },
    )

    rows: dict[str, list[dict]] = {TRAIN: [], DEV_TUNE: [], DEV_EVAL: []}
    for item in items:
        rows[assignment.split_of(item.example_id)].append(
            {
                "candidate_id": item.example_id,
                "normalized_input": normalize_text(item.input_text),
                "root_example_id": item.root,
                "ast_family_id": item.ast_family_id,
            }
        )

    frozen_path = Path(args.frozen)
    if frozen_path.exists():
        frozen_rows = []
        for line in frozen_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            frozen_rows.append(
                {
                    "candidate_id": str(row.get("id", "")),
                    "normalized_input": normalize_text(str(row.get("input", ""))),
                    "root_example_id": str(row.get("id", "")),
                    "ast_family_id": ast_family_id(str(row.get("target_jir", ""))),
                }
            )
        rows["frozen_eval"] = frozen_rows

    overlap = check_overlap(rows)

    print()
    print("split sizes:")
    for name, group in sorted(rows.items()):
        print(f"  {name}: {len(group)}")
    print()
    print("capability distribution:")
    for split, dist in sorted(assignment.capability_distribution.items()):
        print(f"  {split}: {dict(sorted(dist.items()))}")
    print()
    print("overlap (must be empty for train|dev_eval, train|frozen_eval):")
    clean = True
    for pair, keys in sorted(overlap.items()):
        if keys:
            clean = False
            for key, values in sorted(keys.items()):
                print(f"  {pair} {key}: {len(values)} shared")
        else:
            print(f"  {pair}: clean")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "assignment": assignment.to_jsonable(),
                "overlap": overlap,
                "sizes": {k: len(v) for k, v in sorted(rows.items())},
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print()
    print(f"written: {args.output}")
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
