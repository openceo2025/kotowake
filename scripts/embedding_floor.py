"""既存の日本語埋め込みが、述語の同義をどこまで捉えるかを測る（N2 の下限測定）。

    python3 scripts/embedding_floor.py

## 何を測るのか

規則層は参加者も構造も当てるが、述語の**呼び名**を外す。

```text
在庫が尽きたとき  規則層 尽きる   gold 在庫切れ
寄付が集まった場合 規則層 集まる   gold 寄付集約
```

この対応が既存の埋め込み空間で近いなら、NN は同義語辞書を学ばずに
埋め込みから引ける。近くないなら、辞書に相当するものを学ぶ必要がある。

**訓練の前にこれを測る。** 下限が分からないまま学習を回すと、
何が効いたのか分からなくなる（docs/nn-input-layer-design.md §6 N2）。

## 測り方

train tier の各例について、規則層の出す述語と gold の述語を取り出す。
gold 述語の全体を候補集合として、規則層の述語に最も近いものを埋め込みで
選び、正解に当たるかを見る。候補集合の大きさを併記する（当てずっぽうの
基準線になる）。

モデルはローカルにキャッシュ済みのものだけを使う。ダウンロードしない。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

MODEL = "cl-tohoku/bert-base-japanese"
ATOM = re.compile(r"(?:^|もし |ならば |: )([^\s(,=?]+)\(")


def predicates(jir: str) -> list[str]:
    out = []
    for line in jir.splitlines():
        line = line.strip()
        if line.startswith("#") or not line:
            continue
        out.extend(p for p in ATOM.findall(line) if not p.startswith("?"))
    return out


def load_pairs(path: Path) -> list[tuple[str, str]]:
    """(規則層の述語, gold の述語) のうち食い違うものを集める。"""
    pairs: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        meta = row.get("metadata") or {}
        rule_jir = str(meta.get("rule_jir", ""))
        if not rule_jir:
            continue
        gold_preds = predicates(str(row["target_jir"]))
        rule_preds = predicates(rule_jir)
        for gold, rule in zip(gold_preds, rule_preds):
            if gold != rule:
                pairs.append((rule, gold))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure the embedding floor")
    ap.add_argument("--data", default="examples/v2_corpus_train.jsonl")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    pairs = load_pairs(Path(args.data))
    counted = Counter(pairs)
    unique = sorted(counted)
    candidates = sorted({gold for _rule, gold in unique})
    print(f"食い違う述語対: {len(pairs)} 件 / 異なり {len(unique)}")
    print(f"gold 述語の候補集合: {len(candidates)}")
    print(f"当てずっぽうの基準線: {1 / max(len(candidates), 1):.1%}\n")

    # 最頻の gold を常に答える基準線。候補が偏っていると、
    # これだけで高く出る。文字の重なりがこれを超えなければ意味がない。
    gold_freq = Counter()
    for (_rule, gold), n in counted.items():
        gold_freq[gold] += n
    majority, majority_n = gold_freq.most_common(1)[0]
    majority_unique = sum(1 for _r, g in unique if g == majority)
    print(
        f"最頻 gold を常に答える基準線: {majority}\n"
        f"  レコード重み付き {majority_n}/{sum(gold_freq.values())}"
        f" = {majority_n / sum(gold_freq.values()):.1%}\n"
        f"  異なり対       {majority_unique}/{len(unique)}"
        f" = {majority_unique / len(unique):.1%}\n"
    )

    def score(rule: str, cand: str) -> float:
        """文字の重なり（Jaccard）。モデルを要さない下限。"""
        a, b = set(rule), set(cand)
        return len(a & b) / max(len(a | b), 1)

    ranked_for: dict[str, list[str]] = {}
    for rule in {r for r, _g in unique}:
        ranked_for[rule] = sorted(
            candidates, key=lambda c: (-score(rule, c), c)
        )

    top1 = top5 = total = 0
    weighted_top1 = weighted_total = 0
    for (rule, gold), n in counted.items():
        ranked = ranked_for[rule][:5]
        hit1 = ranked[0] == gold
        top1 += hit1
        top5 += gold in ranked
        total += 1
        weighted_top1 += n * hit1
        weighted_total += n

    lines = [
        "文字の重なり（モデル不要の下限）:",
        f"  異なり対 {total}",
        f"  top-1 : {top1}/{total} = {top1 / total:.1%}",
        f"  top-5 : {top5}/{total} = {top5 / total:.1%}",
        f"  レコード重み付き top-1: {weighted_top1}/{weighted_total}"
        f" = {weighted_top1 / weighted_total:.1%}",
        "",
        "最も多い食い違い（上位20）:",
    ]
    for (rule, gold), n in counted.most_common(20):
        best = ranked_for[rule][0]
        mark = "○" if best == gold else "×"
        lines.append(f"  {mark} {n:>4}  {rule} -> {gold}   文字重なりの最近傍: {best}")
    lines += [
        "",
        "注: 事前学習済み埋め込みでの測定は未実施。",
        f"    {MODEL} はトークナイザと config だけがキャッシュされており、",
        "    重みが無い。取得はダウンロードを伴うので、明示的な許可を待つ。",
    ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
