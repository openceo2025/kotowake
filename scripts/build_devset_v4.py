"""dev set v4 のビルドと自己検査（G3b）。

```text
1. レベルごとに文型を起草（scripts/devset_v4/*.py）
2. gold JIR が parse / validate / logic を通ることを機械検査
3. V2Example.from_jir() で AST / logic_result / trace / answer を自動生成
4. 均衡ゲートを scripts/devset_balance.py で確認する
```

## dev_v3 を作り直す理由

dev_v3 は 6 つの均衡ゲートのうち 5 つを満たしている（不足は各層 50 件）。
それでも作り直すのは、**dev_v3 の上で規則層を直したから**である。
自分が直した集合で自分を測れば、その集合はもう代理として機能しない
（roadmap-v3 §G3 の 07-28 追記(2) が同じことを実測している）。

**この集合の上で規則層を直してはならない。** 直した時点で、次に作り直す
理由がまた一つ増える。

## 参照しないもの

```text
凍結 PhaseA / blind / internal_test の中身
calibration の失敗例
```

重複検査でのみ入力を読み合わせる。

    python3 scripts/build_devset_v4.py --output examples/v2_dev_v4.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kotowake.jir.annotation_contract import CONTRACT_VERSION, violations
from kotowake.v2.corpus.profile import profile_rows
from kotowake.v2.corpus.provenance import normalize_text
from kotowake.v2.dataset import V2Example, dump_jsonl, validate_example

LEVELS = ["l0", "l1", "l2", "l3", "l4", "l5", "l6"]

# 均衡ゲート（roadmap-v3 §8.3 G3b）。L0 は 30% 以下、各層 50 件以上。
MIN_PER_LEVEL = 50

# 重複を許さない集合。中身は読まず、入力の正規化だけを突き合わせる。
ISOLATE_FROM = (
    "examples/v2_eval_phaseA.jsonl",
    "examples/evaluation_v2/20260805-v3/calibration.v2.jsonl",
    "examples/evaluation_v2/20260805-v3/internal_test.v2.jsonl",
    "examples/blind_v2/kotowake-blind-v2-20260801-v3.public.jsonl",
    "examples/v2_dev_v3.jsonl",
)


def load_level(name: str):
    try:
        module = importlib.import_module(f"devset_v4.{name}")
    except ModuleNotFoundError:
        return []
    return getattr(module, "ROWS", [])


def main() -> int:
    ap = argparse.ArgumentParser(description="Build dev set v4")
    ap.add_argument("--output", default="examples/v2_dev_v4.jsonl")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    examples: list[V2Example] = []
    failures: list[tuple[str, str, str]] = []
    seen_inputs: set[str] = set()
    duplicates: list[str] = []
    contract_bad: list[str] = []

    for level in LEVELS:
        rows = load_level(level)
        capability = level.upper()
        for index, row in enumerate(rows, start=1):
            text, jir, operator, register, hardness, residual = row
            example_id = f"dv4-{level}-{index:03d}"

            normalized = normalize_text(text)
            if normalized in seen_inputs:
                duplicates.append(f"{example_id}: {text}")
                continue
            seen_inputs.add(normalized)

            bad = violations(jir)
            if bad:
                contract_bad.append(f"{example_id}: {bad[0]}")
                continue

            try:
                example = V2Example.from_jir(
                    example_id=example_id,
                    input=text,
                    target_jir=jir,
                    metadata={
                        "capability": capability,
                        "operator": operator,
                        "register": register,
                        "hardness": hardness,
                        "residual_type": residual,
                        "source": "human",
                        "split": "dev_v4",
                        "annotation_contract": CONTRACT_VERSION,
                    },
                )
            except Exception as exc:
                failures.append((example_id, text, f"{type(exc).__name__}: {exc}"))
                continue

            issues = validate_example(example)
            if issues:
                failures.append((example_id, text, "; ".join(issues)))
                continue
            examples.append(example)

    drafted = sum(len(load_level(level)) for level in LEVELS)
    print(f"起草: {drafted} 行")
    print(f"検証通過: {len(examples)}")
    print(f"検証失敗: {len(failures)}")
    print(f"契約違反: {len(contract_bad)}")
    print(f"入力重複: {len(duplicates)}")
    for example_id, text, reason in failures[:20]:
        print(f"  [{example_id}] {text}")
        print(f"      {reason}")
    for item in contract_bad[:10]:
        print(f"  ! {item}")
    for item in duplicates[:10]:
        print(f"  = {item}")

    if not examples:
        return 1

    rows_json = [e.to_jsonable() for e in examples]
    profile = profile_rows("dev_v4", rows_json)
    counts = Counter(str(r["metadata"]["capability"]) for r in rows_json)
    print()
    print("=== 分布 ===")
    print(f"  行数        : {profile.rows}")
    print(f"  異なる述語  : {len(profile.predicates)}")
    print(f"  述語/行     : {profile.predicates_per_row:.2f}")
    for level in LEVELS:
        name = level.upper()
        have = counts.get(name, 0)
        flag = "OK" if have >= MIN_PER_LEVEL else "不足"
        print(f"  {name}: {have:3d} / {MIN_PER_LEVEL}  {flag}")
    for warning in profile.degeneracy_warnings():
        print(f"  ! {warning}")

    print()
    print("=== 重複検査 ===")
    mine = {normalize_text(str(r["input"])) for r in rows_json}
    for name in ISOLATE_FROM:
        path = root / name
        if not path.is_file():
            continue
        theirs = {
            normalize_text(str(json.loads(x)["input"]))
            for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()
        }
        print(f"  {Path(name).name}: {len(mine & theirs)}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(examples, out)
    print()
    print(f"written: {out} ({len(examples)} examples)")
    return 1 if (args.strict and (failures or contract_bad)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
