"""dev set v3 のビルドと自己検査（roadmap-v3 G3 / 道1）。

docs/eval-set-phaseA-spec.md §10 の作成フローに従う。

```text
1. レベルごとに文型を起草（scripts/devset_v3/*.py）
2. gold JIR が parse / validate / logic を通ることを機械検査
3. V2Example.from_jir() で AST / logic_result / trace / answer を自動生成
4. 分布プロファイルを凍結セットの目標と突き合わせる
5. 凍結セットとの重複がゼロであることを確認（汚染防止）
```

**凍結セットの内容は参照していない。** 仕様書の文型リストのみから起草した。
重複検査でのみ凍結セットを読む（正規化入力と AST family の照合）。

    python3 scripts/build_devset_v3.py --output examples/v2_dev_v3.jsonl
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

from kotowake.v2.corpus.profile import (
    capability_distance,
    extract_predicates,
    profile_rows,
    target_capability_shares,
)
from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, dump_jsonl, validate_example

LEVELS = ["l0", "l1", "l2", "l3", "l4", "l5", "l6"]

# 仕様書 §3 の件数バジェットと難所比率
BUDGET = {
    "L0": (100, 0.40),
    "L1": (70, 0.40),
    "L2": (50, 0.40),
    "L3": (40, 0.30),
    "L4": (50, 0.30),
    "L5": (40, 0.30),
    "L6": (50, 0.20),
}


def load_level(name: str):
    try:
        module = importlib.import_module(f"devset_v3.{name}")
    except ModuleNotFoundError:
        return []
    return getattr(module, "ROWS", [])


def main() -> int:
    ap = argparse.ArgumentParser(description="Build dev set v3")
    ap.add_argument("--output", default="examples/v2_dev_v3.jsonl")
    ap.add_argument("--frozen", default="examples/v2_eval_phaseA.jsonl")
    ap.add_argument("--strict", action="store_true", help="検証失敗があれば非ゼロ終了")
    args = ap.parse_args()

    examples: list[V2Example] = []
    failures: list[tuple[str, str, str]] = []
    seen_inputs: set[str] = set()
    duplicates: list[str] = []

    for level in LEVELS:
        rows = load_level(level)
        capability = level.upper()
        for index, row in enumerate(rows, start=1):
            text, jir, operator, register, hardness, residual = row
            example_id = f"dv3-{level}-{index:03d}"

            normalized = normalize_text(text)
            if normalized in seen_inputs:
                duplicates.append(example_id)
                continue
            seen_inputs.add(normalized)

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
                        "split": "dev_v3",
                    },
                )
            except Exception as e:
                failures.append((example_id, text, f"{type(e).__name__}: {e}"))
                continue

            issues = validate_example(example)
            if issues:
                failures.append((example_id, text, "; ".join(issues)))
                continue
            examples.append(example)

    print(f"起草: {sum(len(load_level(l)) for l in LEVELS)} 行")
    print(f"検証通過: {len(examples)}")
    print(f"検証失敗: {len(failures)}")
    print(f"入力重複でスキップ: {len(duplicates)}")
    if failures:
        print()
        print("=== 失敗（先頭20件） ===")
        for example_id, text, reason in failures[:20]:
            print(f"  [{example_id}] {text}")
            print(f"      {reason}")

    if not examples:
        return 1

    rows_json = [e.to_jsonable() for e in examples]

    # ── 分布プロファイル ──────────────────────────────────────────
    profile = profile_rows("dev_v3", rows_json)
    print()
    print("=== 分布プロファイル ===")
    print(f"  行数           : {profile.rows}")
    print(f"  異なる述語     : {len(profile.predicates)}")
    print(f"  述語/行        : {profile.predicates_per_row:.2f}  （凍結 1.21）")
    print(f"  平均入力長     : {profile.mean_input_length:.1f}")
    print(f"  目標との距離   : {capability_distance(profile):.3f}")
    print(f"  能力層         : {dict(sorted(profile.capability.items()))}")
    for warning in profile.degeneracy_warnings():
        print(f"  ! {warning}")

    print()
    print("=== 仕様書 §3 バジェットとの比較 ===")
    counts = Counter(str(r["metadata"]["capability"]) for r in rows_json)
    residual_counts = Counter(
        str(r["metadata"]["capability"])
        for r in rows_json
        if r["metadata"]["hardness"] == "residual"
    )
    for capability, (target, min_residual) in BUDGET.items():
        have = counts.get(capability, 0)
        res = residual_counts.get(capability, 0)
        share = res / have if have else 0.0
        flag = "OK" if have >= target and share >= min_residual else "不足"
        print(
            f"  {capability}: {have:3}/{target:3}  難所 {res:3} ({share:5.1%} / 目標 {min_residual:.0%})  {flag}"
        )

    # ── 凍結セットとの汚染検査 ───────────────────────────────────
    frozen_path = Path(args.frozen)
    if frozen_path.exists():
        frozen = [
            json.loads(line)
            for line in frozen_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        frozen_inputs = {normalize_text(str(r["input"])) for r in frozen}
        frozen_families = {ast_family_id(str(r["target_jir"])) for r in frozen}
        my_inputs = {normalize_text(str(r["input"])) for r in rows_json}
        my_families = {ast_family_id(str(r["target_jir"])) for r in rows_json}
        shared_inputs = my_inputs & frozen_inputs
        shared_families = (my_families & frozen_families) - {""}
        print()
        print("=== 凍結セットとの汚染検査 ===")
        print(f"  入力の重複     : {len(shared_inputs)}")
        print(f"  AST family 重複: {len(shared_families)}")
        if shared_inputs:
            print(f"  ! 重複入力: {sorted(shared_inputs)[:5]}")

        frozen_predicates = set()
        for r in frozen:
            frozen_predicates.update(extract_predicates(str(r["target_jir"])))
        covered = len(profile.predicates & frozen_predicates)
        print(
            f"  述語の重なり   : {covered}/{len(frozen_predicates)} "
            f"= {covered/max(len(frozen_predicates),1):.1%}"
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(examples, out)
    print()
    print(f"written: {out} ({len(examples)} examples)")

    return 1 if (args.strict and failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
