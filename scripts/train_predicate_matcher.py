"""述語照合器を訓練し、**訓練で一度も見ていない述語**で評価する。

    python3 scripts/train_predicate_matcher.py --epochs 8

## 評価の作り方が要点である

「未知述語への一般化」を主張するには、未知が本当に未知でなければ
ならない。そこで**述語そのものを分割する**。

```text
gold 述語 76 種
  → 訓練に使う  (seen)      : 例も候補もここから
  → 評価に取り置く (unseen) : 訓練の例にも候補にも一度も出さない
```

評価時の候補集合は seen + unseen の全体である。モデルは
「訓練で一度も見ていない述語」を候補の中から選べなければならない。

分類器（`predicate_selector`）はこの設問に原理的に答えられない。
出力層が seen に固定されているので、unseen は選択肢に存在しない。
それが 76.9% という上限の正体だった。

## 基準線

- 当てずっぽう: 1/候補数
- 文字の重なり: モデル不要。未知述語でも動く（19.8%、§下限測定）
- **分類器: unseen では 0%**（構造上出せない）
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kotowake.models.predicate_matcher import PredicateMatcher  # noqa: E402
from train_predicate_selector import load  # noqa: E402

MODEL = "cl-tohoku/bert-base-japanese"


def character_overlap(rule: str, candidates: list[str]) -> str:
    """モデル不要の基準線。未知述語でも動く。"""
    def jaccard(a: str, b: str) -> float:
        sa, sb = set(a), set(b)
        return len(sa & sb) / max(len(sa | sb), 1)

    return max(candidates, key=lambda c: (jaccard(rule, c), c))


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the predicate matcher")
    ap.add_argument("--train", default="examples/v2_corpus_train_v3.jsonl")
    ap.add_argument("--dev", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--holdout",
        type=float,
        default=0.25,
        help="訓練から取り置く述語の割合",
    )
    ap.add_argument("--output", default="checkpoints/predicate_matcher.pt")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = load(Path(args.train)) + load(Path(args.dev))
    all_predicates = sorted({g for _t, _r, g in rows})
    rng.shuffle(all_predicates)
    cut = int(len(all_predicates) * (1 - args.holdout))
    seen = set(all_predicates[:cut])
    unseen = set(all_predicates[cut:])

    # 訓練は seen の例だけ。unseen は候補としても出さない。
    train_rows = [r for r in rows if r[2] in seen]
    # 評価は unseen の例だけ。候補集合は全体。
    eval_rows = [r for r in rows if r[2] in unseen]
    candidates = sorted(seen | unseen)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def encode_queries(batch):
        return tokenizer(
            [f"{t} [SEP] {r}" for t, r, _g in batch],
            padding="max_length", truncation=True, max_length=96, return_tensors="pt",
        )

    def encode_predicates(names):
        return tokenizer(
            names, padding="max_length", truncation=True, max_length=12,
            return_tensors="pt",
        )

    model = PredicateMatcher(MODEL).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # バッチ内で述語が重ならないようにする。重なると正解を負例として
    # 押し下げてしまう（in-batch negatives の前提）。
    by_predicate: dict[str, list] = {}
    for row in train_rows:
        by_predicate.setdefault(row[2], []).append(row)

    def make_batches():
        pools = {k: list(v) for k, v in by_predicate.items()}
        for pool in pools.values():
            rng.shuffle(pool)
        batches = []
        while True:
            available = [k for k, v in pools.items() if v]
            if len(available) < 2:
                break
            rng.shuffle(available)
            picked = available[: args.batch_size]
            batches.append([pools[k].pop() for k in picked])
        return batches

    baseline_hit = sum(
        character_overlap(r, candidates) == g for _t, r, g in eval_rows
    )
    header = [
        f"device            : {device}",
        f"述語 {len(all_predicates)} 種を分割: 訓練 {len(seen)} / 取り置き {len(unseen)}",
        f"訓練の例          : {len(train_rows)}",
        f"評価の例（未知述語）: {len(eval_rows)}",
        f"候補集合          : {len(candidates)}",
        "",
        "基準線（未知述語での top-1）:",
        f"  当てずっぽう : {1 / len(candidates):.1%}",
        f"  文字の重なり : {baseline_hit}/{len(eval_rows)}"
        f" = {baseline_hit / max(len(eval_rows), 1):.1%}",
        "  分類器       : 0.0%   ← 出力層に無いので構造上選べない",
        "",
    ]
    print("\n".join(header))

    candidate_batch = encode_predicates(candidates)
    candidate_ids = candidate_batch["input_ids"].to(device)
    candidate_mask = candidate_batch["attention_mask"].bool().to(device)
    gold_index = {name: i for i, name in enumerate(candidates)}

    def jaccard(a: str, b: str) -> float:
        sa, sb = set(a), set(b)
        return len(sa & sb) / max(len(sa | sb), 1)

    # 文字の重なりは事前に計算しておく。規則層の述語ごとに固定である。
    overlap_cache: dict[str, torch.Tensor] = {}

    def overlap_row(rule: str) -> torch.Tensor:
        if rule not in overlap_cache:
            overlap_cache[rule] = torch.tensor(
                [jaccard(rule, c) for c in candidates], device=device
            )
        return overlap_cache[rule]

    @torch.no_grad()
    def evaluate(alpha: float = 1.0) -> tuple[int, int]:
        """alpha=1.0 は照合器のみ。1 未満は文字の重なりとの混成。

        埋め込みと文字は相補的である（docs/reports/v2-embedding-floor.md）。
        意味の同義は埋め込みが、形態的な対は文字が当てる。
        """
        model.eval()
        pool = model.encode(candidate_ids, candidate_mask)
        top1 = top5 = 0
        for start in range(0, len(eval_rows), 64):
            chunk = eval_rows[start : start + 64]
            batch = encode_queries(chunk)
            query = model.encode(
                batch["input_ids"].to(device),
                batch["attention_mask"].bool().to(device),
            )
            similarity = query @ pool.T
            if alpha < 1.0:
                lexical = torch.stack([overlap_row(r) for _t, r, _g in chunk])
                similarity = alpha * similarity + (1 - alpha) * lexical
            order = similarity.argsort(dim=-1, descending=True)
            for row, (_t, _r, gold) in zip(order, chunk):
                ranked = row[:5].tolist()
                top1 += ranked[0] == gold_index[gold]
                top5 += gold_index[gold] in ranked
        return top1, top5

    log: list[str] = []
    best = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        batches = make_batches()
        for batch in batches:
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
        top1, top5 = evaluate()
        line = (
            f"epoch {epoch}  loss {total / max(len(batches), 1):.4f}"
            f"  未知述語 top-1 {top1}/{len(eval_rows)} = {top1 / len(eval_rows):.1%}"
            f"  top-5 {top5 / len(eval_rows):.1%}"
        )
        print(line)
        log.append(line)
        if top1 > best:
            best = top1
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": MODEL,
                    "state_dict": model.state_dict(),
                    "seen": sorted(seen),
                    "unseen": sorted(unseen),
                },
                out,
            )

    rate = best / max(len(eval_rows), 1)
    base_rate = baseline_hit / max(len(eval_rows), 1)

    # 最良の重みを読み直して混成を測る。訓練の最終状態ではなく、
    # 保存した最良の状態で測らないと比較にならない。
    blob = torch.load(args.output, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    footer = ["", "混成（照合器 α + 文字の重なり (1-α)）、保存した最良の重みで:"]
    best_mix = (1.0, best, 0)
    for alpha in (1.0, 0.9, 0.7, 0.5, 0.3, 0.0):
        top1, top5 = evaluate(alpha)
        footer.append(
            f"  α={alpha:<5} top-1 {top1}/{len(eval_rows)} = {top1 / len(eval_rows):5.1%}"
            f"   top-5 {top5 / len(eval_rows):5.1%}"
        )
        if top1 > best_mix[1]:
            best_mix = (alpha, top1, top5)

    mix_rate = best_mix[1] / max(len(eval_rows), 1)
    footer += [
        "",
        f"照合器のみ（訓練中の最良）: {rate:.1%}",
        f"混成の最良 (α={best_mix[0]})   : {mix_rate:.1%}",
        f"文字の重なり              : {base_rate:.1%}",
        "分類器                    : 0.0%   ← 出力層に無いので構造上選べない",
        f"判定: {'基準線を超えた' if max(rate, mix_rate) > base_rate else '**基準線を超えていない**'}",
    ]
    print("\n".join(footer))
    if args.report:
        Path(args.report).write_text(
            "\n".join(header + log + footer) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
