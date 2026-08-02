"""P4-101 — calibration 全 1187 件の残差監査（**後継あり。使わない**）。

    後継: scripts/p4_102_audit.py

## この台本は撤回済みの数字を出す

命題種別の配列が違うとそこで打ち切るので、**併存する述語・役割の誤りを
数えない**。「残差は構造だけ」「述語・役割の不一致 0 件」という誤った
結論はここから出た。0 件だったのではなく見ていなかった。

真理値の集計も、質問行の `= ?` を数えるため過大に出る（119 対 85）。

比較のために残してあるが、**ここの出力を報告に引かないこと。**

    python3 scripts/p4_101_audit.py --report docs/reports/p4-101-audit.txt

## 標本から全体を推し量らない

P4-100 では先頭 200 件を見て「全件が同じ数字バグ」と読めるように
書いてしまった。**それは言えない。** ここは全件を分類する。

## 分類は排他にする

各誤答をちょうど一つの主分類へ入れ、**合計が誤答総数と一致する**ことを
検算する。一致しなければ分類が漏れているか二重に数えている。

## 役割を確かめてから読む

calibration を語彙構築へ渡さない。`dataset_roles` が始まる前に検証する。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.models.candidate_pool import build_lexicon, predicates_in
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import (
    DatasetRole,
    require_distinct,
    require_role,
    require_training_source,
)
from kotowake.v2.pipeline import run_jir_pipeline

LITERAL = re.compile(r"([^\s(,=?]+)\(([^)]*)\)")
KIND = re.compile(r"^(事実|規則|例外|質問|量化|限定|閉世界|優先)")


def literals(jir: str) -> list[tuple[str, dict[str, str]]]:
    out = []
    for line in jir.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for predicate, args in LITERAL.findall(line):
            if predicate.startswith("?"):
                continue
            slots = {}
            for chunk in args.split(","):
                chunk = chunk.strip()
                if "=" in chunk:
                    role, value = chunk.split("=", 1)
                    slots[role.strip()] = value.strip()
            out.append((predicate, slots))
    return out


def kinds(jir: str) -> list[str]:
    out = []
    for line in jir.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        matched = KIND.match(line)
        out.append(matched.group(1) if matched else "?")
    return out


def truth_values(jir: str) -> list[str]:
    return re.findall(r"=\s*(真|偽|推定真|推定偽|不明|保留|矛盾|\?)", jir)


def classify(sentence: str, rule_jir: str, gold: str, lexicon: set[str]) -> str:
    """誤答をちょうど一つの主分類へ入れる。

    順序が意味を持つ。**下流の症状より上流の原因を優先する。**
    parse できないものの述語を論じても仕方がない。
    """
    if not rule_jir.strip():
        return "1_規則層が何も出せない"

    try:
        result = run_jir_pipeline(rule_jir)
        if not result.parse_ok:
            return "2_parse 失敗"
        if not result.valid_ok:
            return "3_validate 失敗"
    except Exception:
        return "2_parse 失敗"

    gold_kinds, rule_kinds = kinds(gold), kinds(rule_jir)
    if len(gold_kinds) != len(rule_kinds):
        return "4_命題数の不一致"
    if gold_kinds != rule_kinds:
        return "5_命題種別の不一致"

    gold_lits, rule_lits = literals(gold), literals(rule_jir)
    gold_preds = [p for p, _s in gold_lits]
    rule_preds = [p for p, _s in rule_lits]

    if gold_preds != rule_preds:
        missing = set(gold_preds) - lexicon
        if missing:
            return "6_述語不一致（gold 述語が語彙に無い）"
        return "7_述語不一致（語彙にはある）"

    # 述語が揃っているなら、役割・真理値・構造のどれか
    for (_gp, gslots), (_rp, rslots) in zip(gold_lits, rule_lits):
        if gslots != rslots:
            if set(gslots) != set(rslots):
                return "8_役割の欠落または余剰"
            return "9_役割の値が違う"

    if truth_values(gold) != truth_values(rule_jir):
        return "10_真理値・否定・モダリティの不一致"

    if any(k in ("規則", "例外", "量化", "限定") for k in gold_kinds):
        return "11_条件・結論・量化構造の不一致"

    return "12_分類不能（gold 側の疑義を含む）"


def recoverable(sentence: str, gold: str) -> str:
    """gold の述語と役割値が入力表層から回収できるか。

    回収できないものは、候補生成をどう工夫しても入力からは作れない。
    """
    normalized = sentence.replace(" ", "")
    for predicate, slots in literals(gold):
        for value in slots.values():
            if value and value not in normalized:
                return "回収不可（gold の値が入力に無い）"
    return "回収可能"


def main() -> int:
    ap = argparse.ArgumentParser(description="P4-101 full calibration audit")
    ap.add_argument("--train", default="examples/v2_corpus_train_v3.jsonl")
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

    # 役割を確かめてから読む。calibration を語彙側へ渡さない。
    require_distinct(args.train, args.calibration)
    train_evidence = require_training_source(args.train)
    calibration_evidence = require_role(
        args.calibration, DatasetRole.CALIBRATION, audit=args.audit
    )
    lexicon = set(build_lexicon([args.train]))

    rows = [
        json.loads(x)
        for x in Path(args.calibration).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    correct = 0
    categories: Counter[str] = Counter()
    by_capability: Counter[str] = Counter()
    capability_total: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    recovery: Counter[str] = Counter()
    numeric_shaped = numeric_correct = 0

    for record in rows:
        sentence = str(record["input"])
        gold = str(record["target_jir"])
        metadata = record.get("metadata") or {}
        capability = str(metadata.get("capability", "?"))
        source = str(metadata.get("spec_reference", "?")).split("#")[0]
        capability_total[capability] += 1

        try:
            rule_jir = natural_to_jir(sentence)
        except Exception:
            rule_jir = ""

        # 数字付き固有名を含む文かどうか（修復の効き目を測るため）
        has_numeric_name = bool(re.search(r"[^\W\d_][0-9]{2,}", sentence))
        numeric_shaped += has_numeric_name

        try:
            ok = bool(evaluate_jir_prediction(gold, rule_jir).content_match)
        except Exception:
            ok = False

        if ok:
            correct += 1
            by_capability[capability] += 1
            numeric_correct += has_numeric_name
            continue

        category = classify(sentence, rule_jir, gold, lexicon)
        categories[category] += 1
        by_source[source] += 1
        recovery[recoverable(sentence, gold)] += 1

    wrong = len(rows) - correct
    checksum = sum(categories.values())

    lines = [
        "P4-101 — calibration 全件監査",
        "**この台本は後継に置き換えられている（scripts/p4_102_audit.py）。**",
        "  命題種別で早期終了するため、併存する述語・役割の誤りを数えない。",
        "  ここの出力を報告に引かないこと。",
        "=" * 68,
        f"train       : {train_evidence.record_count} 件  役割={train_evidence.role.value}",
        f"              sha256={train_evidence.sha256[:16]}…",
        f"calibration : {calibration_evidence.record_count} 件  役割={calibration_evidence.role.value}",
        f"              sha256={calibration_evidence.sha256[:16]}…",
        f"語彙        : {len(lexicon)}（train のみ）",
        "",
        f"規則層の正解 : {correct}/{len(rows)} = {correct/len(rows):.1%}",
        f"規則層の誤答 : {wrong}",
        f"分類の合計   : {checksum}"
        + ("  ✓ 一致" if checksum == wrong else f"  ✗ 不一致（{wrong} のはず）"),
        "",
        "誤答の主分類（排他）:",
    ]
    for category, n in sorted(categories.items()):
        lines.append(f"  {n:>5}  {category}   ({n/max(wrong,1):.1%})")

    lines += ["", "capability 別の規則層正解率:"]
    for capability in sorted(capability_total):
        hit = by_capability.get(capability, 0)
        lines.append(
            f"  {capability}: {hit:>4}/{capability_total[capability]:<5}"
            f" = {hit/capability_total[capability]:6.1%}"
        )

    lines += ["", "誤答の spec_reference 別:"]
    for source, n in by_source.most_common(8):
        lines.append(f"  {n:>5}  {source}")

    lines += ["", "入力表層からの回収可能性（誤答のみ）:"]
    for kind, n in recovery.most_common():
        lines.append(f"  {n:>5}  {kind}")

    lines += [
        "",
        "数字付き固有名を含む文:",
        f"  {numeric_shaped} 件中 {numeric_correct} 件が正解"
        f" = {numeric_correct/max(numeric_shaped,1):.1%}",
    ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0 if checksum == wrong else 1


if __name__ == "__main__":
    raise SystemExit(main())
