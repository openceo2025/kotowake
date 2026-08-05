"""型付き候補の oracle@k を rule-only と比べる（G2 のゲート）。

    python3 scripts/typed_oracle.py --report docs/reports/v2-g2-typed-oracle.md

## oracle が何を切り分けるか

```text
oracle@k > rule-only  候補集合には正解が届いている。残るのは順位づけの問題
oracle@k = rule-only  候補集合に正解が無い。**モデルを大きくしても選べない**
```

N5 で NN 統合が凍結を悪化させた原因はここにあった。順位づけを直す前に、
候補の側に正解を入れる必要がある。

文型別に見るのは、全体の平均が一つの層に引かれるためである。
`metadata.operator` を文型として使う。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.typed_candidates import typed_candidates


def content_match(gold: str, candidate: str) -> bool:
    try:
        return bool(evaluate_jir_prediction(gold, candidate).content_match)
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="型付き候補の oracle@k")
    ap.add_argument("--dataset", default="examples/v2_dev_v4.jsonl")
    ap.add_argument("--max-candidates", type=int, default=64)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    rows = [
        json.loads(x)
        for x in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    per_operator: dict[str, Counter] = defaultdict(Counter)
    per_capability: dict[str, Counter] = defaultdict(Counter)
    totals = Counter()
    pool_sizes: list[int] = []
    reached_by: Counter = Counter()

    for record in rows:
        meta = record.get("metadata") or {}
        operator = str(meta.get("operator", "?"))
        capability = str(meta.get("capability", "?"))
        gold = str(record["target_jir"])
        try:
            rule = natural_to_jir(str(record["input"]))
        except Exception:
            rule = ""

        pool = typed_candidates(
            str(record["input"]), rule, max_candidates=args.max_candidates
        )
        pool_sizes.append(len(pool))

        rule_ok = content_match(gold, rule)
        hit = next(
            (c for c in pool if content_match(gold, c.jir)),
            None,
        )
        oracle_ok = hit is not None

        for bucket, key in ((per_operator, operator), (per_capability, capability)):
            bucket[key]["n"] += 1
            bucket[key]["rule"] += int(rule_ok)
            bucket[key]["oracle"] += int(oracle_ok)
        totals["n"] += 1
        totals["rule"] += int(rule_ok)
        totals["oracle"] += int(oracle_ok)
        if oracle_ok and not rule_ok:
            reached_by[hit.operation] += 1

    lines = [
        "# G2 — 型付き候補の oracle@k",
        "",
        f"データ: `{args.dataset}`  {totals['n']} 件",
        f"候補上限: {args.max_candidates}  "
        f"実際の候補数 平均 {sum(pool_sizes) / max(len(pool_sizes), 1):.1f} / "
        f"最大 {max(pool_sizes) if pool_sizes else 0}",
        "",
        "```text",
        f"rule-only  {totals['rule']}/{totals['n']}"
        f" = {totals['rule'] / totals['n']:.1%}",
        f"oracle@k   {totals['oracle']}/{totals['n']}"
        f" = {totals['oracle'] / totals['n']:.1%}",
        f"差         +{totals['oracle'] - totals['rule']}",
        "```",
        "",
        "## 文型別",
        "",
        "| 文型 | 件数 | rule-only | oracle@k | 差 |",
        "|---|---|---|---|---|",
    ]
    improved_operators = 0
    for name in sorted(per_operator):
        row = per_operator[name]
        gain = row["oracle"] - row["rule"]
        if gain > 0:
            improved_operators += 1
        lines.append(
            f"| {name} | {row['n']} | {row['rule']} | {row['oracle']} | "
            f"{'+' if gain else ''}{gain} |"
        )

    lines += ["", "## 能力層別", "", "| 層 | 件数 | rule-only | oracle@k | 差 |", "|---|---|---|---|---|"]
    for name in sorted(per_capability):
        row = per_capability[name]
        gain = row["oracle"] - row["rule"]
        lines.append(
            f"| {name} | {row['n']} | {row['rule']} | {row['oracle']} | "
            f"{'+' if gain else ''}{gain} |"
        )

    lines += ["", "## 届かせた操作", "", "```text"]
    for name, count in reached_by.most_common():
        lines.append(f"{name:<16}{count}")
    if not reached_by:
        lines.append("なし")
    lines += ["```", ""]

    gate = improved_operators >= 2 and totals["oracle"] > totals["rule"]
    lines += [
        "## ゲート",
        "",
        f"複数の文型で oracle@k > rule-only: "
        f"**{'達成' if gate else '未達'}**"
        f"（改善した文型 {improved_operators} 種）",
        "",
    ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
