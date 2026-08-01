"""事前学習済み BERT を符号化器にした述語選択器を訓練し、文字版と比べる。

    python3 scripts/train_selector_bert.py --epochs 6

## なぜ比べるのか

単語単独の埋め込み類似度は、文字の重なりにすら負けた
（10.7% 対 15.3%、docs/reports/v2-embedding-floor.md）。
つまり「埋め込みは効かない」と結論しかけたが、内訳を見ると

```text
チェックする -> 確認する   文字 ×   埋込 ○
出す        -> 提出する   文字 ○   埋込 ×
```

**相補的である。** 埋め込みは意味の同義を、文字は形態的な対を当てる。
であれば、埋め込みを辞書引きに使うのではなく符号化器の初期値にして、
文脈ごと読ませた方がよい。それを測る。

比較対象は文字から学習した版の dev 47.1%。基準線は dev 最頻の 20.5%。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kotowake.models.predicate_selector import BertPredicateSelector  # noqa: E402
from train_predicate_selector import load  # noqa: E402

MODEL = "cl-tohoku/bert-base-japanese"


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the BERT-encoder selector")
    ap.add_argument("--train", default="examples/v2_corpus_train_v3.jsonl")
    ap.add_argument("--dev", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default="")
    ap.add_argument("--output", default="checkpoints/selector_bert.pt")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = load(Path(args.train))
    dev_rows = load(Path(args.dev))
    label_names = sorted({g for _t, _r, g in train_rows})
    labels = {name: i for i, name in enumerate(label_names)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def batch_of(rows):
        sent = tokenizer(
            [t for t, _r, _g in rows],
            padding="max_length",
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        rule = tokenizer(
            [r for _t, r, _g in rows],
            padding="max_length",
            truncation=True,
            max_length=12,
            return_tensors="pt",
        )
        y = torch.tensor([labels.get(g, -1) for _t, _r, g in rows])
        return TensorDataset(
            sent["input_ids"],
            sent["attention_mask"].bool(),
            rule["input_ids"],
            rule["attention_mask"].bool(),
            y,
        )

    train_loader = DataLoader(
        batch_of(train_rows), batch_size=args.batch_size, shuffle=True
    )
    dev_loader = DataLoader(batch_of(dev_rows), batch_size=64)

    model = BertPredicateSelector(MODEL, len(labels)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    dev_counts = Counter(g for _t, _r, g in dev_rows)
    dev_major = dev_counts.most_common(1)[0]
    reachable = sum(1 for _t, _r, g in dev_rows if g in labels)

    header = [
        f"device        : {device}",
        f"train / dev   : {len(train_rows)} / {len(dev_rows)}",
        f"到達可能上限  : {reachable}/{len(dev_rows)} = {reachable/len(dev_rows):.1%}",
        f"dev 最頻基準線: {dev_major[1]/len(dev_rows):.1%}",
        "文字版の実績  : 47.1%",
        "",
    ]
    print("\n".join(header))

    log: list[str] = []
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for sent, smask, rule, rmask, y in train_loader:
            sent, smask, rule, rmask, y = (
                t.to(device) for t in (sent, smask, rule, rmask, y)
            )
            optimiser.zero_grad()
            loss = criterion(model(sent, smask, rule, rmask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += float(loss) * y.size(0)

        model.eval()
        correct = seen = hit_reachable = 0
        with torch.no_grad():
            for sent, smask, rule, rmask, y in dev_loader:
                sent, smask, rule, rmask, y = (
                    t.to(device) for t in (sent, smask, rule, rmask, y)
                )
                pred = model(sent, smask, rule, rmask).argmax(dim=-1)
                correct += int(((pred == y) & (y >= 0)).sum())
                hit_reachable += int((y >= 0).sum())
                seen += int(y.numel())
        accuracy = correct / seen
        if accuracy > best:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": MODEL,
                    "state_dict": model.state_dict(),
                    "labels": label_names,
                },
                out,
            )
        best = max(best, accuracy)
        line = (
            f"epoch {epoch}  loss {total/len(train_rows):.4f}"
            f"  dev {correct}/{seen} = {accuracy:.1%}"
            f"  （到達可能分 {correct/max(hit_reachable,1):.1%}）"
        )
        print(line)
        log.append(line)

    footer = [
        "",
        f"最良 dev: {best:.1%}",
        f"文字版  : 47.1%",
        f"判定    : {'BERT が上回った' if best > 0.471 else 'BERT は上回らなかった'}",
    ]
    print("\n".join(footer))
    if args.report:
        Path(args.report).write_text(
            "\n".join(header + log + footer) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
