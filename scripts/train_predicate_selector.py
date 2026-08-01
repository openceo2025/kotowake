"""述語選択器を訓練する（N3 の一部）。

    python3 scripts/train_predicate_selector.py --epochs 30

## 何を測るのか

学習した数字を、必ず基準線と並べて出す。基準線を書かない報告は、
「何もしていないモデル」を「効いている」と読ませてしまう。

```text
当てずっぽう      1/ラベル数
最頻ラベル        dev で 20.5%
文字の重なり      train で 19.8%（最頻に負けている）
```

dev は quality-gated held-out
（`examples/v2_corpus_dev_tierfix_v4.jsonl`、train と4軸の重なり 0）。
dev のラベルの 11/28 は train に無いので、**上限は 76.9%** である。
そこも併記する。

凍結セットはここでは触らない。最終測定専用である。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.models.predicate_selector import PredicateSelector, SelectorConfig

ATOM = re.compile(r"(?:^|もし |ならば |: )([^\s(,=?]+)\(")
PAD, UNK = 0, 1


def predicates(jir: str) -> list[str]:
    out: list[str] = []
    for line in jir.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.extend(p for p in ATOM.findall(line) if not p.startswith("?"))
    return out


def load(path: Path) -> list[tuple[str, str, str]]:
    """(自然文, 規則層の述語, gold の述語) を集める。"""
    rows: list[tuple[str, str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        record = json.loads(raw)
        rule_jir = str((record.get("metadata") or {}).get("rule_jir", ""))
        if not rule_jir:
            continue
        text = str(record["input"])
        for gold, rule in zip(predicates(str(record["target_jir"])), predicates(rule_jir)):
            if gold != rule:
                rows.append((text, rule, gold))
    return rows


def encode(text: str, vocab: dict[str, int], length: int) -> list[int]:
    ids = [vocab.get(ch, UNK) for ch in text[:length]]
    return ids + [PAD] * (length - len(ids))


def to_tensors(rows, vocab, labels, max_len, rule_len):
    sent = torch.tensor([encode(t, vocab, max_len) for t, _r, _g in rows])
    rule = torch.tensor([encode(r, vocab, rule_len) for _t, r, _g in rows])
    y = torch.tensor([labels.get(g, -1) for _t, _r, g in rows])
    return TensorDataset(sent, (sent != PAD), rule, (rule != PAD), y)


def evaluate(model, loader, device) -> tuple[int, int, int]:
    """(正解, 全体, 到達可能な全体) を返す。ラベルが未知の例は当てられない。"""
    model.eval()
    correct = total = reachable = 0
    with torch.no_grad():
        for sent, smask, rule, rmask, y in loader:
            sent, smask, rule, rmask, y = (
                t.to(device) for t in (sent, smask, rule, rmask, y)
            )
            pred = model(sent, smask, rule, rmask).argmax(dim=-1)
            correct += int(((pred == y) & (y >= 0)).sum())
            reachable += int((y >= 0).sum())
            total += int(y.numel())
    return correct, total, reachable


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the predicate selector")
    ap.add_argument("--train", default="examples/v2_corpus_train_v3.jsonl")
    ap.add_argument("--dev", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="checkpoints/predicate_selector.pt")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = load(Path(args.train))
    dev_rows = load(Path(args.dev))

    chars = sorted({ch for t, r, _g in train_rows for ch in t + r})
    vocab = {ch: i + 2 for i, ch in enumerate(chars)}
    label_names = sorted({g for _t, _r, g in train_rows})
    labels = {name: i for i, name in enumerate(label_names)}

    max_len = min(200, max(len(t) for t, _r, _g in train_rows))
    rule_len = min(24, max(len(r) for _t, r, _g in train_rows))

    train_ds = to_tensors(train_rows, vocab, labels, max_len, rule_len)
    dev_ds = to_tensors(dev_rows, vocab, labels, max_len, rule_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=256)

    model = PredicateSelector(
        SelectorConfig(vocab_size=len(vocab) + 2, num_labels=len(labels))
    ).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    # 基準線
    train_major = Counter(g for _t, _r, g in train_rows).most_common(1)[0]
    dev_counts = Counter(g for _t, _r, g in dev_rows)
    dev_major = dev_counts.most_common(1)[0]
    dev_reachable = sum(1 for _t, _r, g in dev_rows if g in labels)

    header = [
        f"device            : {device}",
        f"train             : {len(train_rows)} 例 / ラベル {len(labels)}",
        f"dev (held-out)    : {len(dev_rows)} 例 / ラベル {len(dev_counts)}",
        f"dev の到達可能上限: {dev_reachable}/{len(dev_rows)}"
        f" = {dev_reachable / len(dev_rows):.1%}",
        "",
        "基準線:",
        f"  当てずっぽう      : {1 / len(labels):.1%}",
        f"  train 最頻ラベル  : {train_major[0]} {train_major[1] / len(train_rows):.1%}",
        f"  dev 最頻ラベル    : {dev_major[0]} {dev_major[1] / len(dev_rows):.1%}"
        "   ← これを超えなければ意味がない",
        "",
    ]
    print("\n".join(header))

    best = 0.0
    log: list[str] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for sent, smask, rule, rmask, y in train_loader:
            sent, smask, rule, rmask, y = (
                t.to(device) for t in (sent, smask, rule, rmask, y)
            )
            optimiser.zero_grad()
            loss = criterion(model(sent, smask, rule, rmask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total_loss += float(loss) * y.size(0)
        schedule.step()

        correct, total, reachable = evaluate(model, dev_loader, device)
        accuracy = correct / total
        of_reachable = correct / max(reachable, 1)
        line = (
            f"epoch {epoch:>3}  loss {total_loss / len(train_rows):.4f}"
            f"  dev {correct}/{total} = {accuracy:.1%}"
            f"  （到達可能分では {of_reachable:.1%}）"
        )
        print(line)
        log.append(line)
        if accuracy > best:
            best = accuracy
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": model.config.__dict__,
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "labels": label_names,
                    "max_len": max_len,
                    "rule_len": rule_len,
                },
                out,
            )

    verdict = (
        "最頻基準線を超えた" if best > dev_major[1] / len(dev_rows) else "**基準線を超えていない**"
    )
    footer = [
        "",
        f"最良 dev 正解率: {best:.1%}",
        f"dev 最頻基準線  : {dev_major[1] / len(dev_rows):.1%}",
        f"判定            : {verdict}",
    ]
    print("\n".join(footer))
    if args.report:
        Path(args.report).write_text(
            "\n".join(header + log + footer) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
