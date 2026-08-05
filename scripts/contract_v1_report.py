"""契約 v1 移行後の状態を測る（G3a のゲート報告）。

隔離した行を分母から外した数字と、外さない数字の両方を出す。
外した方だけを載せると、都合の悪い行を隔離して数字を上げられる。

    python3 scripts/contract_v1_report.py --report docs/reports/v2-g3a-contract.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.logic_result import compare_logic_results
from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.jir.annotation_contract import CONTRACT_VERSION, violations
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import require_policy
from kotowake.v2.eval_policy import contract_of, resolve
from kotowake.v2.pipeline import run_jir_pipeline

ROOT = Path(__file__).resolve().parent.parent
QUARANTINE = (
    ROOT / "docs/contract/contract-v1-quarantine.json",
    ROOT / "docs/contract/contract-v1-quarantine-eval.json",
)
MIGRATION = ROOT / "docs/contract/jir-annotation-contract-v1.migration.json"


def held_ids() -> set[str]:
    out: set[str] = set()
    for path in QUARANTINE:
        if not path.is_file():
            continue
        held = json.loads(path.read_text(encoding="utf-8"))
        for ids in held.get("ids", {}).values():
            out |= {str(i) for i in ids}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="契約 v1 の状態を測る")
    ap.add_argument("--policy", default="calibration-20260805-v3")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    policy = resolve(args.policy)
    evidence = require_policy(policy)
    rows = [
        json.loads(x)
        for x in policy.resolved_dataset().read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    held = held_ids()

    total: Counter = Counter()
    content: Counter = Counter()
    applicable: Counter = Counter()
    logic: Counter = Counter()
    quarantined: Counter = Counter()
    gold_bad = 0
    pred_bad = 0

    for record in rows:
        level = str((record.get("metadata") or {}).get("capability", "?"))
        example_id = str(record.get("id", ""))
        total[level] += 1
        if example_id in held:
            quarantined[level] += 1
        if violations(str(record.get("target_jir") or "")):
            gold_bad += 1
        try:
            jir = natural_to_jir(str(record["input"]))
        except Exception:
            jir = ""
        if jir and violations(jir):
            pred_bad += 1
        try:
            if evaluate_jir_prediction(str(record["target_jir"]), jir).content_match:
                content[level] += 1
        except Exception:
            pass
        try:
            got = run_jir_pipeline(jir).logic_result if jir else None
        except Exception:
            got = None
        comparison = compare_logic_results(record.get("logic_result"), got)
        if comparison.applicable:
            applicable[level] += 1
            if comparison.match:
                logic[level] += 1

    lines = [
        "# G3a — 注釈契約 v1 移行後の状態",
        "",
        f"契約: `{CONTRACT_VERSION}`",
        f"成果物: `{policy.name}`（契約 {contract_of(policy.name)}）",
        f"dataset sha256: `{evidence.sha256[:24]}…`  {len(rows)} 件",
        "",
        "## 契約適合",
        "",
        "```text",
        f"gold の契約違反      : {gold_bad}",
        f"規則層出力の契約違反  : {pred_bad}",
        f"隔離（R4 未適合の疑い）: {len(held & {str(r.get('id','')) for r in rows})}",
        "```",
        "",
        "## 能力層別",
        "",
        "| 層 | 件数 | 隔離 | content | logic 一致 / 適用 |",
        "|---|---|---|---|---|",
    ]
    for level in sorted(total):
        lines.append(
            f"| {level} | {total[level]} | {quarantined[level]} | "
            f"{content[level]} | {logic[level]} / {applicable[level]} |"
        )

    all_total = sum(total.values())
    all_content = sum(content.values())
    all_logic = sum(logic.values())
    all_applicable = sum(applicable.values())
    held_here = sum(quarantined.values())
    hard = [k for k in total if k != "L0"]
    hard_total = sum(total[k] for k in hard)
    hard_content = sum(content[k] for k in hard)

    lines += [
        "",
        "## まとめ",
        "",
        "```text",
        f"全体          content {all_content}/{all_total}"
        f" = {all_content / all_total:.1%}"
        f"   logic {all_logic}/{all_applicable} = {all_logic / all_applicable:.1%}",
        f"L0 を除く      content {hard_content}/{hard_total}"
        f" = {hard_content / hard_total:.1%}",
        f"隔離を除く分母  content {all_content}/{all_total - held_here}"
        f" = {all_content / (all_total - held_here):.1%}",
        "```",
        "",
        "隔離を除いた分母も併記する。**除いた方だけを載せれば、",
        "都合の悪い行を隔離して数字を上げられる。**",
        "",
        f"実際、隔離した {held_here} 件は現在すべて content 不一致であり、"
        "分母から外すと率は上がる。",
        "隔離の理由は「点が取れないから」ではなく「gold が契約 R4 に反しているから」で、",
        "再注釈は独立した経路で行う（規則層の出力を書き写すと、測るものが無くなる）。",
        "",
    ]

    if MIGRATION.is_file():
        manifest = json.loads(MIGRATION.read_text(encoding="utf-8"))
        totals = manifest.get("totals", {})
        lines += [
            "## 移行の差分",
            "",
            "```text",
            f"走査        {totals.get('records', 0)} 件",
            f"違反（前）  {totals.get('violations_before', 0)}",
            f"書き換え    {totals.get('rewritten', 0)}",
            f"隔離        {totals.get('quarantined', 0)}",
            f"parse 破壊  {totals.get('parse_break', 0)}",
            "```",
            "",
            f"据え置き（封緘済み / manifest が hash で参照）: "
            f"{len(manifest.get('held_at_v0', []))} ファイル",
            "",
        ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
