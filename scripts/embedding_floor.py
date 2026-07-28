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


def _rank_by_embedding(
    rules: list[str], candidates: list[str]
) -> dict[str, list[str]]:
    """事前学習済み BERT の埋め込みで、候補を近い順に並べる。

    語を単独で通し、padding を除いた平均プーリングを取る。
    文脈は与えない — ここで測りたいのは「語の意味が空間に入っているか」
    だけであり、文脈の利用は N3 の差分器の仕事である。
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()

    @torch.no_grad()
    def embed(words: list[str]) -> "torch.Tensor":
        batch = tokenizer(words, return_tensors="pt", padding=True, truncation=True)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return torch.nn.functional.normalize(pooled, dim=-1)

    similarity = embed(rules) @ embed(candidates).T
    order = similarity.argsort(dim=-1, descending=True)
    return {
        rule: [candidates[i] for i in order[index].tolist()]
        for index, rule in enumerate(rules)
    }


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
    ap.add_argument(
        "--no-embeddings",
        action="store_true",
        help="事前学習済みモデルを使わず、モデル不要の下限だけを出す",
    )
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

    embed_ranked: dict[str, list[str]] | None = None
    if not args.no_embeddings:
        embed_ranked = _rank_by_embedding(
            sorted({r for r, _g in unique}), candidates
        )

    def measure(ranking: dict[str, list[str]]) -> tuple[int, int, int, int, int]:
        top1 = top5 = total = weighted_top1 = weighted_total = 0
        for (rule, gold), n in counted.items():
            ranked = ranking[rule][:5]
            hit1 = ranked[0] == gold
            top1 += hit1
            top5 += gold in ranked
            total += 1
            weighted_top1 += n * hit1
            weighted_total += n
        return top1, top5, total, weighted_top1, weighted_total

    lines: list[str] = []
    methods = [("文字の重なり（モデル不要）", ranked_for)]
    if embed_ranked is not None:
        methods.append((f"事前学習済み埋め込み（{MODEL}）", embed_ranked))

    for name, ranking in methods:
        t1, t5, total, w1, wtotal = measure(ranking)
        lines += [
            f"{name}:",
            f"  top-1 : {t1}/{total} = {t1 / total:.1%}",
            f"  top-5 : {t5}/{total} = {t5 / total:.1%}",
            f"  レコード重み付き top-1: {w1}/{wtotal} = {w1 / wtotal:.1%}",
            "",
        ]

    lines.append("最も多い食い違い（上位20）:")
    for (rule, gold), n in counted.most_common(20):
        char_best = ranked_for[rule][0]
        row = f"  {n:>4}  {rule} -> {gold}"
        row += f"   文字={'○' if char_best == gold else '×'}{char_best}"
        if embed_ranked is not None:
            emb_best = embed_ranked[rule][0]
            row += f"   埋込={'○' if emb_best == gold else '×'}{emb_best}"
        lines.append(row)

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
