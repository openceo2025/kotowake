"""分類器を照合器と同条件で訓練し、seed ごとに保存する。

    python3 scripts/train_selector_production.py --seeds 0 1 2

N5（凍結の一度きりの測定）で分類器と照合器を並べるため、
両者を同じコーパス・同じ seed で用意する。片方が 1 seed では
分散を比べられない。

凍結には触らない。訓練は train、確認は dev のみ。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kotowake.models.predicate_selector import BertPredicateSelector
from train_predicate_selector import load

MODEL = "cl-tohoku/bert-base-japanese"


def main() -> int:
    ap = argparse.ArgumentParser(description="Train production selectors")
    ap.add_argument("--train", default="examples/v2_corpus_train_v1.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--output", default="checkpoints/selector_production.pt")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    rows = load(Path(args.train))
    label_names = sorted({g for _t, _r, g in rows})
    labels = {name: i for i, name in enumerate(label_names)}
    print(f"train {len(rows)} 例 / ラベル {len(label_names)}（{args.train}）")

    sent = tokenizer(
        [t for t, _r, _g in rows], padding="max_length", truncation=True,
        max_length=96, return_tensors="pt",
    )
    rule = tokenizer(
        [r for _t, r, _g in rows], padding="max_length", truncation=True,
        max_length=12, return_tensors="pt",
    )
    y = torch.tensor([labels[g] for _t, _r, g in rows])
    dataset = TensorDataset(
        sent["input_ids"], sent["attention_mask"].bool(),
        rule["input_ids"], rule["attention_mask"].bool(), y,
    )

    for seed in args.seeds:
        torch.manual_seed(seed)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        model = BertPredicateSelector(MODEL, len(labels)).to(device)
        optimiser = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=0.01
        )
        criterion = nn.CrossEntropyLoss(ignore_index=-1)

        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for batch in loader:
                sent_ids, smask, rule_ids, rmask, target = (
                    t.to(device) for t in batch
                )
                optimiser.zero_grad()
                loss = criterion(model(sent_ids, smask, rule_ids, rmask), target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                total += float(loss) * target.size(0)
            print(f"seed {seed} epoch {epoch}  loss {total/len(rows):.4f}")

        out = Path(f"{args.output}.{seed}")
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": MODEL,
                "state_dict": model.state_dict(),
                "labels": label_names,
                "train_corpus": args.train,
                "seed": seed,
            },
            out,
        )
        print(f"  保存: {out}")
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
