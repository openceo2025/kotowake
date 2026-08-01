"""2283 件版と 2372 件版を A/B で比べる。

    python3 scripts/ab_corpus_versions.py --seeds 0 1 2

## 何を比べるのか

追加した 89 件は現行 train に無い述語を 84 種持ち込む。
**閉じた分類器に薄いラベルを大量に足すと不安定になりうる**ので、
分類器（`predicate_selector`）と開語彙の照合器（`predicate_matcher`）を
分けて見る。

dev は変更しない（`examples/v2_corpus_dev_tierfix_v4.jsonl`、366 件）。
凍結には触らない。

## 報告する数字

```text
content_match   最終指標。全か無か
述語精度        分類器の当たり
role_f1         役割の当たり
修正件数        規則層のみでは落ちていたが、NN を通して直った数
破壊件数        規則層のみでは通っていたが、NN が壊した数
seed 分散       複数 seed の振れ幅
```

**破壊件数 0 を必須条件とする。** 直した数が多くても、
規則層が正しく出せていたものを壊すなら採用しない。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.models.predicate_selector import BertPredicateSelector
from kotowake.models.repair import RepairProposal, build_candidates, predicates_in
from kotowake.v2.ranker import Candidate, CandidateSet, rank_candidate_set
from train_predicate_selector import load

MODEL = "cl-tohoku/bert-base-japanese"
THRESHOLD = 0.5  # N4 で dev 上に決めた値。ここでは動かさない


def train_selector(train_rows, labels, tokenizer, device, epochs, seed, batch_size, lr):
    torch.manual_seed(seed)

    def batch_of(rows):
        sent = tokenizer(
            [t for t, _r, _g in rows], padding="max_length", truncation=True,
            max_length=96, return_tensors="pt",
        )
        rule = tokenizer(
            [r for _t, r, _g in rows], padding="max_length", truncation=True,
            max_length=12, return_tensors="pt",
        )
        y = torch.tensor([labels.get(g, -1) for _t, _r, g in rows])
        return TensorDataset(
            sent["input_ids"], sent["attention_mask"].bool(),
            rule["input_ids"], rule["attention_mask"].bool(), y,
        )

    loader = DataLoader(batch_of(train_rows), batch_size=batch_size, shuffle=True)
    model = BertPredicateSelector(MODEL, len(labels)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    for _epoch in range(epochs):
        model.train()
        for sent, smask, rule, rmask, y in loader:
            sent, smask, rule, rmask, y = (
                t.to(device) for t in (sent, smask, rule, rmask, y)
            )
            optimiser.zero_grad()
            loss = criterion(model(sent, smask, rule, rmask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
    return model.eval()


def evaluate(model, labels_list, tokenizer, device, dev_rows, dev_docs):
    """述語精度と、ranker を通した content_match を測る。"""
    # 述語精度
    label_index = {name: i for i, name in enumerate(labels_list)}
    correct = reachable = 0
    with torch.no_grad():
        for start in range(0, len(dev_rows), 64):
            chunk = dev_rows[start : start + 64]
            sent = tokenizer(
                [t for t, _r, _g in chunk], padding="max_length", truncation=True,
                max_length=96, return_tensors="pt",
            )
            rule = tokenizer(
                [r for _t, r, _g in chunk], padding="max_length", truncation=True,
                max_length=12, return_tensors="pt",
            )
            pred = model(
                sent["input_ids"].to(device), sent["attention_mask"].bool().to(device),
                rule["input_ids"].to(device), rule["attention_mask"].bool().to(device),
            ).argmax(dim=-1).tolist()
            for guess, (_t, _r, gold) in zip(pred, chunk):
                if gold in label_index:
                    reachable += 1
                    correct += labels_list[guess] == gold

    # 文書単位（ranker 経由）
    matched = fixed = broke = 0
    role_f1_total = 0.0
    with torch.no_grad():
        for record in dev_docs:
            rule_jir = str((record.get("metadata") or {}).get("rule_jir", ""))
            gold = str(record["target_jir"])
            if not rule_jir:
                continue
            was = bool(evaluate_jir_prediction(gold, rule_jir).content_match)
            preds = predicates_in(rule_jir)
            repairs: list[RepairProposal] = []
            if preds:
                text = str(record["input"])
                sent = tokenizer(
                    [text] * len(preds), padding="max_length", truncation=True,
                    max_length=96, return_tensors="pt",
                )
                rule = tokenizer(
                    preds, padding="max_length", truncation=True, max_length=12,
                    return_tensors="pt",
                )
                logits = model(
                    sent["input_ids"].to(device),
                    sent["attention_mask"].bool().to(device),
                    rule["input_ids"].to(device),
                    rule["attention_mask"].bool().to(device),
                )
                probability = torch.softmax(logits, dim=-1)
                best = probability.argmax(dim=-1)
                repairs = [
                    RepairProposal(
                        original=original,
                        replacement=labels_list[index],
                        confidence=float(probability[row, index]),
                    )
                    for row, (original, index) in enumerate(zip(preds, best.tolist()))
                ]
            built = build_candidates(rule_jir, repairs, rule_confidence=THRESHOLD)
            result = rank_candidate_set(
                CandidateSet(
                    example_id=str(record.get("id", "")),
                    input=str(record["input"]),
                    candidates=tuple(
                        Candidate(candidate_id=cid, jir=jir, model_score=score)
                        for cid, jir, score in built
                    ),
                    expected_jir="",
                )
            )
            chosen = result.best.jir if result.best else rule_jir
            scores = evaluate_jir_prediction(gold, chosen)
            now = bool(scores.content_match)
            matched += now
            role_f1_total += scores.role_f1
            fixed += now and not was
            broke += was and not now

    total_docs = sum(
        1 for r in dev_docs if (r.get("metadata") or {}).get("rule_jir")
    )
    return {
        "predicate_accuracy": correct / max(reachable, 1),
        "content_match": matched / max(total_docs, 1),
        "role_f1": role_f1_total / max(total_docs, 1),
        "fixed": fixed,
        "broke": broke,
        "docs": total_docs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="A/B two corpus versions")
    ap.add_argument("--a", default="examples/v2_corpus_train.jsonl")
    ap.add_argument("--b", default="examples/v2_corpus_train_v1.jsonl")
    ap.add_argument("--dev", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    dev_rows = load(Path(args.dev))
    dev_docs = [
        json.loads(x)
        for x in Path(args.dev).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    arms = {}
    for name, path in (("A(2283)", args.a), ("B(2372)", args.b)):
        rows = load(Path(path))
        labels_list = sorted({g for _t, _r, g in rows})
        arms[name] = (rows, labels_list, {n: i for i, n in enumerate(labels_list)})
        print(f"{name}: 例 {len(rows)} / ラベル {len(labels_list)}")

    a_labels = set(arms["A(2283)"][1])
    b_labels = set(arms["B(2372)"][1])
    print(f"B にだけあるラベル: {len(b_labels - a_labels)}\n")

    results: dict[str, list[dict]] = {name: [] for name in arms}
    for seed in args.seeds:
        for name, (rows, labels_list, labels) in arms.items():
            model = train_selector(
                rows, labels, tokenizer, device,
                args.epochs, seed, args.batch_size, args.lr,
            )
            scores = evaluate(
                model, labels_list, tokenizer, device, dev_rows, dev_docs
            )
            results[name].append(scores)
            print(
                f"seed {seed} {name}: "
                f"content_match {scores['content_match']:.1%} "
                f"述語 {scores['predicate_accuracy']:.1%} "
                f"role_f1 {scores['role_f1']:.3f} "
                f"直し {scores['fixed']} 壊し {scores['broke']}"
            )
            del model
            torch.cuda.empty_cache()

    lines = ["", "=" * 68, f"A/B 比較（seed {args.seeds}、dev は変更なし {len(dev_docs)} 件）", "=" * 68]
    for metric, fmt in (
        ("content_match", "{:.1%}"),
        ("predicate_accuracy", "{:.1%}"),
        ("role_f1", "{:.3f}"),
        ("fixed", "{:.1f}"),
        ("broke", "{:.1f}"),
    ):
        lines.append(f"\n{metric}:")
        for name in arms:
            values = [r[metric] for r in results[name]]
            mean = statistics.mean(values)
            spread = statistics.pstdev(values) if len(values) > 1 else 0.0
            shown = " ".join(fmt.format(v) for v in values)
            lines.append(
                f"  {name}: 平均 {fmt.format(mean)}  分散(母標準偏差) {spread:.4f}"
                f"   各seed [{shown}]"
            )

    broke_total = sum(r["broke"] for name in arms for r in results[name])
    lines += [
        "",
        f"破壊件数の合計: {broke_total}",
        "判定: " + ("破壊 0 の必須条件を満たす" if broke_total == 0 else "**破壊が出た。採用しない**"),
    ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
