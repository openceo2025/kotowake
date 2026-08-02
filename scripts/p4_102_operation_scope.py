"""単一の候補操作で到達可能な範囲を、同時分布から見積もる。

## なぜ周辺分布では決められないか

multi-label の集計は「述語 187 件 (100%)」と出る。だがそれは
**述語だけが違う例が 187 件ある**という意味ではない。構造も役割も
同時に違う例が含まれている。

> 構造、述語、役割が同時に違う例を、構造候補だけで到達可能と
> 数えてはいけない。

したがって、食い違う項目の**組み合わせ**で数える。
一種類の操作で直せるのは、その操作が触る項目**だけ**が違う例である。

## 何を出すか

```text
組み合わせごとの件数
ここで定義した単一 facet 操作それぞれの到達件数
```

**候補数の上限は出さない。** 実際に候補を生成していないのに
「入力の名詞 × 動詞」のような数字を上限として出すのは、
測定ではなく当て推量である。候補生成器を実装してから、
その生成結果から測る。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.residual_audit import differing_facets
from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import DatasetRole, require_role

# 一種類の操作が触ってよい項目。
# 述語候補は述語しか変えられない。構造候補は命題の数と種別を変える。
OPERATIONS = {
    "述語候補（入力表層に根拠を持つ）": {"述語", "質問アトム", "規則の条件", "規則の結論"},
    "型付き構造修復候補": {
        "命題種別ごとの件数",
        "質問アトム",
        "規則の条件",
        "規則の結論",
        "量化子",
        "変数",
        "domain",
        "閉世界",
        "限定",
    },
    "役割修復候補": {"役割名", "役割値", "質問アトム"},
    "真理値・モダリティ修復候補": {"真理値", "モダリティ", "質問アトム"},
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Scope a single candidate operation")
    ap.add_argument(
        "--calibration",
        default="examples/evaluation_v2/20260801-v2/calibration.v2.jsonl",
    )
    ap.add_argument(
        "--audit",
        default="examples/evaluation_v2/20260801-v2/materialization-audit.json",
    )
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    require_role(args.calibration, DatasetRole.CALIBRATION, audit=args.audit)
    rows = [
        json.loads(x)
        for x in Path(args.calibration).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    combinations: Counter[tuple[str, ...]] = Counter()
    reachable: Counter[str] = Counter()
    capability_of: dict[tuple[str, ...], Counter[str]] = {}
    wrong = 0

    for record in rows:
        sentence = str(record["input"])
        gold = str(record["target_jir"])
        capability = str((record.get("metadata") or {}).get("capability", "?"))
        try:
            rule_jir = natural_to_jir(sentence)
        except Exception:
            rule_jir = ""
        try:
            if evaluate_jir_prediction(gold, rule_jir).content_match:
                continue
        except Exception:
            pass

        wrong += 1
        labels = tuple(sorted(differing_facets(gold, rule_jir)))
        combinations[labels] += 1
        capability_of.setdefault(labels, Counter())[capability] += 1

        for name, touchable in OPERATIONS.items():
            if set(labels) <= touchable:
                reachable[name] += 1

    lines = [
        "P4-102 — 単一操作で到達可能な範囲（同時分布）",
        "=" * 70,
        f"誤答: {wrong} 件",
        "",
        "食い違う項目の組み合わせ（多い順）:",
    ]
    for labels, n in combinations.most_common(12):
        caps = capability_of[labels]
        lines.append(
            f"  {n:>5}  {' + '.join(labels) if labels else '（差なし）'}"
        )
        lines.append(f"          capability: {dict(caps.most_common())}")

    lines += [
        "",
        "**ここで定義した**単一 facet 操作で到達可能な件数",
        "（その操作が触る項目だけが違う例）:",
    ]
    for name in OPERATIONS:
        n = reachable.get(name, 0)
        lines.append(f"  {n:>5}  {name}   ({n/max(wrong,1):.1%})")

    lines += [
        "",
        "注意して読むこと:",
        "  ・上は **OPERATIONS に列挙した四つ** についての数字である。",
        "    「任意の単一操作で到達 0 件」を意味しない。ここに無い操作",
        "    （例えばアトム全体を作り直す操作）は測っていない。",
        "  ・構造・述語・役割が同時に違う例を、構造候補だけで到達可能と",
        "    数えてはいけない。上はその条件で数えている。",
        "  ・候補数の上限は載せない。候補生成器を実装して実際に",
        "    生成させてから測る。生成していないものを見積もらない。",
    ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
