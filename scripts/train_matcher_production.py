"""実運用向けの照合器を訓練する（述語の取り置きをしない）。

    python3 scripts/train_matcher_production.py --seeds 0 1 2

## 取り置き版との違い

`train_predicate_matcher.py` は述語を seen/unseen に割って
**未知述語への一般化を測る**ための実験である。取り置いた述語は
訓練に使わないので、そのまま使うと訓練データを捨てていることになる。

こちらは train の全述語を使う。測るのは一般化ではなく、
**規則層と繋いだときに最終指標が動くか**である。

dev は変更しない。凍結には触らない。

## 候補集合は gold を見ない

`models/candidate_pool` が組む。語彙は train の gold から作り、
dev / frozen からは作らない（`build_lexicon` が拒否する）。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kotowake.models.candidate_pool import build_lexicon, candidate_pool
from kotowake.models.predicate_matcher import PredicateMatcher
from train_predicate_selector import load

MODEL = "cl-tohoku/bert-base-japanese"


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the production matcher")
    ap.add_argument("--train", default="examples/v2_corpus_train_v3.jsonl")
    ap.add_argument("--dev", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--output", default="checkpoints/matcher_production.pt")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    train_rows = load(Path(args.train))
    dev_rows = load(Path(args.dev))
    lexicon = build_lexicon([args.train])

    dev_docs = [
        json.loads(x)
        for x in Path(args.dev).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    # dev の各例について候補集合を組む。gold は見ない。
    pools = []
    for record in dev_docs:
        rule_jir = str((record.get("metadata") or {}).get("rule_jir", ""))
        pools.append(candidate_pool(rule_jir, str(record["input"]), lexicon))
    covered = sum(
        1
        for record, pool in zip(dev_docs, pools)
        if all(
            p in pool
            for p in __import__(
                "kotowake.models.candidate_pool", fromlist=["predicates_in"]
            ).predicates_in(str(record["target_jir"]))
        )
    )

    header = [
        f"device      : {device}",
        f"train       : {len(train_rows)} 例（{args.train}）",
        f"語彙        : {len(lexicon)}（train の gold から。dev/frozen は使わない）",
        f"dev         : {len(dev_docs)} 文書 / {len(dev_rows)} 述語対",
        f"候補集合    : 平均 {statistics.mean(len(p) for p in pools):.0f} 件",
        f"gold 到達率 : {covered}/{len(dev_docs)} = {covered/len(dev_docs):.1%}"
        "   ← 候補に gold が入っている割合。上限になる",
        "",
    ]
    print("\n".join(header))

    def encode_queries(batch):
        return tokenizer(
            [f"{t} [SEP] {r}" for t, r, _g in batch],
            padding="max_length", truncation=True, max_length=96, return_tensors="pt",
        )

    def encode_predicates(names):
        return tokenizer(
            list(names), padding="max_length", truncation=True, max_length=12,
            return_tensors="pt",
        )

    by_predicate: dict[str, list] = {}
    for row in train_rows:
        by_predicate.setdefault(row[2], []).append(row)

    log: list[str] = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = PredicateMatcher(MODEL).to(device)
        optimiser = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=0.01
        )

        for epoch in range(1, args.epochs + 1):
            # バッチ内で述語が重ならないようにする（in-batch negatives の前提）
            pools_by_pred = {k: list(v) for k, v in by_predicate.items()}
            for bucket in pools_by_pred.values():
                rng.shuffle(bucket)
            model.train()
            total = 0.0
            batches = 0
            while True:
                available = [k for k, v in pools_by_pred.items() if v]
                if len(available) < 2:
                    break
                rng.shuffle(available)
                batch = [pools_by_pred[k].pop() for k in available[: args.batch_size]]
                queries = encode_queries(batch)
                positives = encode_predicates([g for _t, _r, g in batch])
                optimiser.zero_grad()
                loss = model(
                    queries["input_ids"].to(device),
                    queries["attention_mask"].bool().to(device),
                    positives["input_ids"].to(device),
                    positives["attention_mask"].bool().to(device),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                total += float(loss)
                batches += 1
            line = f"seed {seed} epoch {epoch}  loss {total/max(batches,1):.4f}"
            print(line)
            log.append(line)

        out = Path(args.output if len(args.seeds) == 1 else f"{args.output}.{seed}")
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": MODEL,
                "state_dict": model.state_dict(),
                "lexicon": list(lexicon),
                "train_corpus": args.train,
                "seed": seed,
            },
            out,
        )
        log.append(f"seed {seed} -> {out}")
        print(f"  保存: {out}")
        del model
        torch.cuda.empty_cache()

    text = "\n".join(header + log)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
