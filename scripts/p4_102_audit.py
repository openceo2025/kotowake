"""P4-102 — calibration 全件の再監査（AST 断面ベース、早期終了なし）。

    python3 scripts/p4_102_audit.py --report docs/reports/p4-102-audit.txt

## 前の監査器との違い

前版（`p4_101_audit.py`）は命題種別の**配列**を比べ、違えば打ち切っていた。
そのため

- 種別が違う例に併存する述語・役割の誤りを数えていない
- 命題の順序だけが違う例まで種別不一致に入れていた

結果として「残差は構造だけ」「述語・役割の不一致 0 件」という
誤った結論を出した。0 件だったのではなく**見ていなかった**。

ここでは排他の主分類と、独立した multi-label 集計を両方出す。
**主分類で multi-label を打ち切らない。**

## 契約は hash で確かめる

件数だけでは、同じ件数のまま 1 バイト書き換えた集合が通る。
train は boundary manifest の `source_sha256`、calibration は
materialization audit の `outputs.calibration_v2.sha256` と照合する。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.logic_result import summarize_logic_results
from kotowake.evaluation.residual_audit import (
    FACET_LABELS,
    differing_facets,
    primary_category,
    surface_presence,
)
from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import (
    require_distinct,
    require_policy,
    require_row_contract,
)
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100.harness import PreflightError, preflight_logic_results
from kotowake.v2.pipeline import run_jir_pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="P4-102 residual re-audit")
    # パスではなく policy 名を受け取る。パスを受け取れば policy を迂回できる。
    ap.add_argument("--train-policy", default="train-active-v3")
    ap.add_argument("--calibration-policy", default="calibration-20260801-v2")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    # --- 契約。下流へ渡す前に確かめる。
    #
    # **policy 名から解決する。** manifest のパスを引数で受け取らない。
    # 受け取れば policy を迂回できる（偽 manifest を指せる）。
    train_policy = resolve(args.train_policy)
    calibration_policy = resolve(args.calibration_policy)
    require_distinct(
        train_policy.resolved_dataset(), calibration_policy.resolved_dataset()
    )
    train_evidence = require_policy(train_policy)
    calibration_evidence = require_policy(calibration_policy)
    require_row_contract(
        calibration_policy.resolved_dataset(),
        corpus_tier="evaluation_only",
        eval_split="calibration",
        review_status="approved",
    )
    calibration_path = calibration_policy.resolved_dataset()

    rows = [
        json.loads(x)
        for x in calibration_path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    # preflight: 保存済み logic_result が target_jir の再実行と一致するか。
    # **一件でも合わなければ、印字して続行せず止める。** 続行すれば、
    # 以降の論理指標が保存値と再計算値のどちらを見ているか分からなくなる。
    try:
        preflight_logic_results(rows)
    except PreflightError as exc:
        print(f"preflight に失敗した。監査を実行しない: {exc}", file=sys.stderr)
        return 2

    correct = 0
    primary: Counter[str] = Counter()
    facet_counts: Counter[str] = Counter()
    recovery: Counter[str] = Counter()
    by_capability_correct: Counter[str] = Counter()
    capability_total: Counter[str] = Counter()
    capability_primary: dict[str, Counter[str]] = {}
    logic_pairs = []

    def logic_of(jir: str):
        try:
            return run_jir_pipeline(jir).logic_result
        except Exception:
            return None

    for record in rows:
        sentence = str(record["input"])
        gold = str(record["target_jir"])
        capability = str((record.get("metadata") or {}).get("capability", "?"))
        capability_total[capability] += 1

        try:
            rule_jir = natural_to_jir(sentence)
        except Exception:
            rule_jir = ""

        logic_pairs.append((logic_of(gold), logic_of(rule_jir)))

        try:
            ok = bool(evaluate_jir_prediction(gold, rule_jir).content_match)
        except Exception:
            ok = False
        if ok:
            correct += 1
            by_capability_correct[capability] += 1
            continue

        category = primary_category(gold, rule_jir)
        primary[category] += 1
        capability_primary.setdefault(capability, Counter())[category] += 1
        # **主分類とは独立に**、食い違う項目を全部数える。
        for label in differing_facets(gold, rule_jir):
            facet_counts[label] += 1
        recovery[surface_presence(sentence, gold)] += 1

    wrong = len(rows) - correct
    checksum = sum(primary.values())
    logic = summarize_logic_results(logic_pairs)

    lines = [
        "P4-102 — calibration 再監査（AST 断面ベース）",
        "=" * 70,
        f"train       : {train_evidence.record_count} 件"
        f"  sha256={train_evidence.sha256[:16]}…  boundary 照合済み",
        f"calibration : {calibration_evidence.record_count} 件"
        f"  sha256={calibration_evidence.sha256[:16]}…  audit 照合済み",
        "              全行 corpus_tier=evaluation_only / eval_split=calibration"
        " / review_status=approved",
        "preflight   : 保存済み logic_result と target_jir 再実行が全件一致"
        "（一件でも欠落・不一致なら実行しない）",
        "",
        f"規則層の正解 : {correct}/{len(rows)} = {correct/len(rows):.1%}",
        f"規則層の誤答 : {wrong}",
        f"主分類の合計 : {checksum}"
        + ("  ✓ 一致" if checksum == wrong else f"  ✗ 不一致（{wrong} のはず）"),
        "",
        "論理結果（意味比較。query_id・順序を無視）:",
        "  " + logic.render().replace("\n", "\n  "),
        "",
        "排他の主分類:",
    ]
    for category, n in sorted(primary.items()):
        lines.append(f"  {n:>5}  {category}   ({n/max(wrong,1):.1%})")

    lines += [
        "",
        "multi-label（主分類とは独立に、誤答全件で数える）:",
    ]
    for label, _attribute in FACET_LABELS:
        n = facet_counts.get(label, 0)
        lines.append(f"  {n:>5}  {label}   ({n/max(wrong,1):.1%})")

    lines += ["", "capability 別:"]
    for capability in sorted(capability_total):
        hit = by_capability_correct.get(capability, 0)
        total = capability_total[capability]
        lines.append(
            f"  {capability}: 正解 {hit:>4}/{total:<5} = {hit/total:6.1%}"
        )
        for category, n in sorted(capability_primary.get(capability, {}).items()):
            lines.append(f"        {n:>4}  {category}")

    lines += [
        "",
        "gold の役割値が入力表層にあるか（誤答のみ）:",
        "  ※ 表層に無いものが「導出可能か」はここでは判定しない。",
        "     候補生成器を実装して実際に作らせてから測る。",
    ]
    for kind, n in recovery.most_common():
        lines.append(f"  {n:>5}  {kind}")

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0 if checksum == wrong else 1


if __name__ == "__main__":
    raise SystemExit(main())
