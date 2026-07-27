"""非凍結データを語彙分離つきで分割し直す（roadmap-v3 G3 / B）。

新しいデータは作らない。既存の非凍結コーパスを、
**述語語彙まで分離した** train / dev_tune / dev_eval に切り直す。

理由（2026-07-26 の G3 診断）:

```text
現在の dev_eval は述語の 96.0% を dev_tune と共有しており、
汎化ではなく再現を測っている。そのため dev で +25.7 ポイントの改善が
凍結セットでは +1.1 ポイントにしかならなかった。
```

テンプレート生成器で作り直す道は採らない。
docs/eval-set-phaseA-spec.md が「テンプレ生成器が作れる文しか入らないため
規則パーサが最初から解ける」と警告しており、同じ病理を再生産するため。

    python3 scripts/corpus_resplit.py --output data/corpus/splits_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.profile import (
    capability_distance,
    compare,
    extract_predicates,
    profile_rows,
)
from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.corpus.splits import (
    DEV_EVAL,
    DEV_TUNE,
    TRAIN,
    GroupItem,
    assign_splits,
    build_groups,
    check_overlap,
    largest_group_ratio,
    vocabulary_overlap,
)

NON_FROZEN = [
    "examples/v2_golden.jsonl",
    "examples/v2_golden_expanded.jsonl",
    "examples/v2_golden_l4_l5.jsonl",
    "examples/v2_golden_l6.jsonl",
    "examples/v2_golden_phase3_200.jsonl",
    "examples/v2_dev_tune.jsonl",
    "examples/v2_dev_pool_v2.jsonl",
    "examples/v2_dev_eval.jsonl",
]


def load(path: str) -> list[dict]:
    source = Path(path)
    if not source.exists():
        return []
    return [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-split non-frozen data by vocabulary")
    ap.add_argument("--output", default="data/corpus/splits_v2.json")
    ap.add_argument("--report", default="docs/reports/v2-g3-resplit.md")
    args = ap.parse_args()

    rows: list[dict] = []
    seen: set[str] = set()
    for path in NON_FROZEN:
        for row in load(path):
            example_id = str(row.get("id", ""))
            if not example_id or example_id in seen:
                continue
            seen.add(example_id)
            rows.append(row)
    print(f"non-frozen pool: {len(rows)} unique examples")

    by_id = {str(r["id"]): r for r in rows}
    items = [
        GroupItem(
            example_id=str(row["id"]),
            root_example_id=str(row.get("metadata", {}).get("root_example_id", ""))
            or str(row["id"]),
            ast_family_id=ast_family_id(str(row.get("target_jir", ""))),
            input_text=str(row.get("input", "")),
            capability=str(row.get("metadata", {}).get("capability", "")),
            predicates=extract_predicates(str(row.get("target_jir", ""))),
        )
        for row in rows
    ]

    lines: list[str] = ["# G3/B: 語彙分離つきの再分割", ""]
    lines.append(f"- 非凍結プール: {len(rows)} 例（新規生成なし）")
    lines.append("")

    results = {}
    for label, by_vocab in (("意味族のみ（従来）", False), ("意味族 + 述語語彙", True)):
        groups = build_groups(items, by_vocabulary=by_vocab)
        ratio = largest_group_ratio(groups, len(items))
        print(f"{label}: {len(groups)} groups, 最大グループ比 {ratio:.1%}")
        results[label] = {"groups": len(groups), "largest_ratio": ratio}
        if ratio > 0.5:
            print(f"  -> 退化。全体の {ratio:.0%} が1グループに畳まれ分割不能。")
            results[label]["degenerate"] = True
            continue
        results[label]["degenerate"] = False

        assignment = assign_splits(
            items,
            ratios={TRAIN: 0.7, DEV_TUNE: 0.15, DEV_EVAL: 0.15},
            by_vocabulary=by_vocab,
        )
        buckets: dict[str, list[GroupItem]] = {TRAIN: [], DEV_TUNE: [], DEV_EVAL: []}
        for item in items:
            buckets[assignment.split_of(item.example_id)].append(item)

        train_side = buckets[TRAIN] + buckets[DEV_TUNE]
        overlap = vocabulary_overlap(train_side, buckets[DEV_EVAL])
        results[label]["sizes"] = {k: len(v) for k, v in buckets.items()}
        results[label]["vocabulary_overlap"] = overlap

        rows_for = {
            name: [
                {
                    "candidate_id": i.example_id,
                    "normalized_input": normalize_text(i.input_text),
                    "root_example_id": i.root,
                    "ast_family_id": i.ast_family_id,
                }
                for i in bucket
            ]
            for name, bucket in buckets.items()
        }
        results[label]["family_overlap"] = check_overlap(rows_for)

        dev_eval_rows = [by_id[i.example_id] for i in buckets[DEV_EVAL]]
        profile = profile_rows(f"dev_eval ({label})", dev_eval_rows)
        results[label]["dev_eval_profile"] = profile.to_jsonable()
        results[label]["dev_eval_capability_distance"] = capability_distance(profile)

        print(
            f"  sizes={results[label]['sizes']} "
            f"語彙重なり(dev_eval側)={overlap['right_covered_by_left']:.1%} "
            f"能力層距離={capability_distance(profile):.3f}"
        )

    lines.append("| 分割方式 | グループ数 | 最大グループ比 | dev_eval の語彙重なり | 能力層距離 |")
    lines.append("|---|---|---|---|---|")
    for label, data in results.items():
        if data.get("degenerate"):
            lines.append(
                f"| {label} | {data['groups']} | {data['largest_ratio']:.1%} | 分割不能 | — |"
            )
            continue
        lines.append(
            f"| {label} | {data['groups']} | {data['largest_ratio']:.1%} | "
            f"**{data['vocabulary_overlap']['right_covered_by_left']:.1%}** | "
            f"{data['dev_eval_capability_distance']:.3f} |"
        )
    lines.append("")
    lines.append("現行 dev_eval の語彙重なりは 96.0%。低いほど汎化を測れている。")
    lines.append("")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    print()
    print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
