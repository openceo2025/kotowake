"""N4 — 規則層と NN 修復案を ranker に通し、閾値を dev で決める。

    python3 scripts/n4_ranker_integration.py --sweep

## 何を確かめるのか

選択器を無条件に当てると 19 件直して **4 件壊す**
（docs/reports/v2-predicate-selector.md）。壊すのは規則層が偶然
当てていた述語を書き換えた場合である。

そこで確信度で足切りし、閾値を下回れば規則層を残す。
**壊した 4 件を回収しつつ、直した 19 件をなるべく残せるか**を測る。

閾値は dev で決める。gold は閾値の決定には使うが、
**推論時には使わない**（`rank_candidate_set` に expected_jir を渡さない）。
渡してしまえば ranker が gold を見て並べ替えることになり、
測っているものが評価ではなく答え合わせになる。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.models.repair import RepairProposal, build_candidates, predicates_in
from kotowake.v2.ranker import Candidate, CandidateSet, rank_candidate_set


def load_selector(device: str):
    from transformers import AutoTokenizer

    from kotowake.models.predicate_selector import BertPredicateSelector

    blob = torch.load(
        "checkpoints/selector_bert.pt", map_location=device, weights_only=False
    )
    labels = blob["labels"]
    model = BertPredicateSelector(blob["model_name"], len(labels)).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(blob["model_name"])

    def propose(text: str, preds: list[str]) -> list[RepairProposal]:
        sent = tokenizer(
            [text] * len(preds),
            padding="max_length",
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        rule = tokenizer(
            preds,
            padding="max_length",
            truncation=True,
            max_length=12,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(
                sent["input_ids"].to(device),
                sent["attention_mask"].bool().to(device),
                rule["input_ids"].to(device),
                rule["attention_mask"].bool().to(device),
            )
            probability = torch.softmax(logits, dim=-1)
            best = probability.argmax(dim=-1)
        return [
            RepairProposal(
                original=original,
                replacement=labels[index],
                confidence=float(probability[row, index]),
            )
            for row, (original, index) in enumerate(zip(preds, best.tolist()))
        ]

    return propose


def main() -> int:
    ap = argparse.ArgumentParser(description="N4 ranker integration")
    ap.add_argument("--data", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--sweep", action="store_true", help="閾値を掃引する")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    propose = load_selector(device)

    rows = [
        json.loads(x)
        for x in Path(args.data).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    # 提案は一度だけ作り、閾値だけを変えて掃引する
    cases = []
    for record in rows:
        rule_jir = str((record.get("metadata") or {}).get("rule_jir", ""))
        if not rule_jir:
            continue
        preds = predicates_in(rule_jir)
        repairs = propose(str(record["input"]), preds) if preds else []
        cases.append(
            (
                str(record.get("id") or record.get("example_id", "")),
                str(record["input"]),
                str(record["target_jir"]),
                rule_jir,
                repairs,
            )
        )

    def run(threshold: float) -> tuple[int, int, int]:
        """(一致, 直った, 壊した) を返す。"""
        matched = fixed = broke = 0
        for example_id, text, gold, rule_jir, repairs in cases:
            was = bool(evaluate_jir_prediction(gold, rule_jir).content_match)
            built = build_candidates(rule_jir, repairs, rule_confidence=threshold)
            result = rank_candidate_set(
                CandidateSet(
                    example_id=example_id,
                    input=text,
                    candidates=tuple(
                        Candidate(candidate_id=cid, jir=jir, model_score=score)
                        for cid, jir, score in built
                    ),
                    expected_jir="",  # 推論時に gold は無い
                )
            )
            best = result.best
            now = (
                bool(evaluate_jir_prediction(gold, best.jir).content_match)
                if best
                else False
            )
            matched += now
            fixed += now and not was
            broke += was and not now
        return matched, fixed, broke

    baseline = sum(
        bool(evaluate_jir_prediction(g, r).content_match)
        for _i, _t, g, r, _p in cases
    )
    total = len(cases)
    lines = [
        f"対象      : {total} 件（{args.data}）",
        f"規則層のみ: {baseline}/{total} = {baseline / total:.1%}",
        "",
        "閾値ごとの結果（規則層の確信度。修復案がこれを超えたときだけ採る）:",
        f"  {'閾値':<10}{'一致':<18}{'直った':<10}{'壊した'}",
    ]
    thresholds = (
        [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999] if args.sweep else [args.threshold]
    )
    best_row = None
    for threshold in thresholds:
        matched, fixed, broke = run(threshold)
        lines.append(
            f"  {threshold:<10}{matched}/{total} = {matched / total:5.1%}"
            f"      {fixed:<10}{broke}"
        )
        if best_row is None or matched > best_row[1]:
            best_row = (threshold, matched, fixed, broke)

    if best_row:
        threshold, matched, fixed, broke = best_row
        lines += [
            "",
            f"最良: 閾値 {threshold} で {matched}/{total} = {matched / total:.1%}",
            f"  規則層のみからの差: {matched - baseline:+d} 件"
            f" = {(matched - baseline) / total * 100:+.1f}pt",
            f"  直った {fixed} / 壊した {broke}",
        ]

    text_out = "\n".join(lines)
    print(text_out)
    if args.report:
        Path(args.report).write_text(text_out + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
