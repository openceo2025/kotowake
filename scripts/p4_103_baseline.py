"""P4-103A — 規則層の編集前後を直接比べるための予測保存と比較。

    # 編集前
    python3 scripts/p4_103_baseline.py --save /tmp/p4103-before.jsonl
    # 編集後
    python3 scripts/p4_103_baseline.py --compare /tmp/p4103-before.jsonl

## なぜ保存してから編集するのか

「何件変わったか」は、変わる前の出力が手元に無ければ言えない。
編集してから「たぶんこれくらい」と見積もるのは測定ではない。

## 信頼済み policy と eval-semantic-key.v1 を使う

比較の定義が前回と違えば、数字を並べても意味がない。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.logic_result import compare_logic_results
from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import require_policy, require_row_contract
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100.harness import PreflightError, preflight_logic_results
from kotowake.v2.pipeline import run_jir_pipeline


def load_calibration(policy_name: str) -> list[dict]:
    policy = resolve(policy_name)
    require_policy(policy)
    path = policy.resolved_dataset()
    require_row_contract(
        path,
        corpus_tier="evaluation_only",
        eval_split="calibration",
        review_status="approved",
    )
    rows = [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    preflight_logic_results(rows)
    return rows


def predict(rows: list[dict]) -> list[dict]:
    out = []
    for record in rows:
        sentence = str(record["input"])
        try:
            jir = natural_to_jir(sentence)
        except Exception as exc:
            jir = ""
        out.append(
            {
                "id": str(record.get("id", "")),
                "capability": str((record.get("metadata") or {}).get("capability", "?")),
                "jir": jir,
            }
        )
    return out


def measure(rows: list[dict], predictions: list[dict]) -> dict:
    """content / logic / pipeline を一度に測る。"""
    content: set[str] = set()
    logic_ok: set[str] = set()
    logic_applicable: set[str] = set()
    parse_ok: set[str] = set()
    valid_ok: set[str] = set()
    grounded: set[str] = set()
    condition_ok: set[str] = set()

    for record, prediction in zip(rows, predictions):
        example_id = prediction["id"]
        gold = str(record["target_jir"])
        jir = prediction["jir"]

        try:
            if evaluate_jir_prediction(gold, jir).content_match:
                content.add(example_id)
        except Exception:
            pass

        # 条件 literal だけの一致（文書全体の一致とは分けて数える）
        if _conditions_of(gold) and _conditions_of(gold) == _conditions_of(jir):
            condition_ok.add(example_id)

        stored = record.get("logic_result")
        try:
            actual = run_jir_pipeline(jir).logic_result if jir else None
        except Exception:
            actual = None
        comparison = compare_logic_results(stored, actual)
        if comparison.applicable:
            logic_applicable.add(example_id)
            if comparison.match:
                logic_ok.add(example_id)

        try:
            result = run_jir_pipeline(jir)
            if result.parse_ok:
                parse_ok.add(example_id)
            if result.valid_ok:
                valid_ok.add(example_id)
            if result.grounded:
                grounded.add(example_id)
        except Exception:
            pass

    return {
        "content": content,
        "logic_ok": logic_ok,
        "logic_applicable": logic_applicable,
        "parse_ok": parse_ok,
        "valid_ok": valid_ok,
        "grounded": grounded,
        "condition_ok": condition_ok,
    }


def _conditions_of(jir: str) -> tuple:
    """規則・例外の条件 literal だけを正準形で取り出す。"""
    try:
        from kotowake.evaluation.semantic_key import canonical_literal
        from kotowake.jir.ast import AstDocument

        document = AstDocument.from_jir_text(jir)
    except Exception:
        return ()
    return tuple(
        sorted(
            canonical_literal(condition)
            for rule in document.rules
            for condition in rule.conditions
        )
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="P4-103A before/after comparison")
    ap.add_argument("--policy", default="calibration-20260801-v2")
    ap.add_argument("--save", default="", help="現在の予測をここへ保存する")
    ap.add_argument("--compare", default="", help="保存済み予測と比べる")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    try:
        rows = load_calibration(args.policy)
    except PreflightError as exc:
        print(f"preflight 失敗: {exc}", file=sys.stderr)
        return 2

    predictions = predict(rows)

    if args.save:
        Path(args.save).write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n",
            encoding="utf-8",
        )
        after = measure(rows, predictions)
        print(f"予測を保存: {args.save}  {len(predictions)} 件")
        print(f"content_match: {len(after['content'])}/{len(rows)}"
              f" = {len(after['content'])/len(rows):.1%}")
        print(f"logic_result_match: {len(after['logic_ok'])}"
              f"/{len(after['logic_applicable'])}")
        return 0

    if not args.compare:
        ap.error("--save か --compare のどちらかが要る")

    before_predictions = [
        json.loads(x)
        for x in Path(args.compare).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    before_by_id = {p["id"]: p for p in before_predictions}

    changed = [
        p for p in predictions if before_by_id.get(p["id"], {}).get("jir") != p["jir"]
    ]
    before = measure(rows, [before_by_id[p["id"]] for p in predictions])
    after = measure(rows, predictions)

    capability_of = {p["id"]: p["capability"] for p in predictions}

    def split(ids: set[str]) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for example_id in ids:
            counts[capability_of.get(example_id, "?")] += 1
        return dict(sorted(counts.items()))

    content_fixed = after["content"] - before["content"]
    content_broke = before["content"] - after["content"]
    logic_fixed = after["logic_ok"] - before["logic_ok"]
    logic_broke = before["logic_ok"] - after["logic_ok"]

    # **二つは別のものである。**
    #   condition_changed    : 条件集合の出力が変わった
    #   condition_gold_match : 条件集合が gold と一致した
    # 前者を後者と読み替えると「直った」と言えないものを直ったと数える。
    # P4-103A の報告で実際にその取り違えをした。
    condition_changed = {
        p["id"]
        for p in predictions
        if _conditions_of(before_by_id[p["id"]]["jir"]) != _conditions_of(p["jir"])
    }
    condition_gold_fixed = after["condition_ok"] - before["condition_ok"]
    condition_gold_broke = before["condition_ok"] - after["condition_ok"]

    total = len(rows)
    lines = [
        "P4-103A — 規則層の編集前後（calibration 1187 件）",
        "=" * 66,
        f"予測 JIR が変わった件数 : {len(changed)}",
        f"  capability 別         : {split({p['id'] for p in changed})}",
        "",
        f"content_match  前: {len(before['content'])}/{total}"
        f" = {len(before['content'])/total:.1%}",
        f"               後: {len(after['content'])}/{total}"
        f" = {len(after['content'])/total:.1%}",
        f"  fix   : {len(content_fixed)}   {split(content_fixed)}",
        f"  break : {len(content_broke)}   {split(content_broke)}",
        "",
        "条件集合（condition_changed と condition_gold_match は別物）:",
        f"  condition_changed    : {len(condition_changed)}"
        f"   {split(condition_changed)}",
        "      出力が変わっただけ。gold と一致したとは言っていない",
        f"  condition_gold_match 前: {len(before['condition_ok'])}"
        f"   {split(before['condition_ok'])}",
        f"  condition_gold_match 後: {len(after['condition_ok'])}"
        f"   {split(after['condition_ok'])}",
        f"    fix   : {len(condition_gold_fixed)}   {split(condition_gold_fixed)}",
        f"    break : {len(condition_gold_broke)}   {split(condition_gold_broke)}",
        "  ※ 文書全体の一致とはさらに別に数えている",
        "",
        f"logic_result_match  前: {len(before['logic_ok'])}"
        f"/{len(before['logic_applicable'])}",
        f"                    後: {len(after['logic_ok'])}"
        f"/{len(after['logic_applicable'])}",
        f"  fix   : {len(logic_fixed)}   {split(logic_fixed)}",
        f"  break : {len(logic_broke)}   {split(logic_broke)}",
        "",
        "pipeline（自己整合性。gold 意味との一致ではない）:",
    ]
    for name in ("parse_ok", "valid_ok", "grounded"):
        broke = before[name] - after[name]
        lines.append(
            f"  {name:<10} 前 {len(before[name])} / 後 {len(after[name])}"
            f"   break {len(broke)}"
        )

    lines += ["", "capability 別の content_match:"]
    for capability in sorted({p["capability"] for p in predictions}):
        ids = {p["id"] for p in predictions if p["capability"] == capability}
        lines.append(
            f"  {capability}: 前 {len(before['content'] & ids)}/{len(ids)}"
            f"  後 {len(after['content'] & ids)}/{len(ids)}"
        )

    # L1 で「既に正しかった logic」が保たれたか
    l1 = {p["id"] for p in predictions if p["capability"] == "L1"}
    lines += [
        "",
        f"L1 で編集前に logic 一致していた件数: {len(before['logic_ok'] & l1)}",
        f"  そのうち編集後も一致            : {len(before['logic_ok'] & after['logic_ok'] & l1)}",
    ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
