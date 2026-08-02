"""P4-100 — 方式 A と B を calibration 上で 3 seed 比較する。

    python3 scripts/p4_100_compare.py --seeds 0 1 2

## 公平さのために揃えるもの

```text
候補集合   同一（v2/p4_100/candidates が決定的に生成）
データ     同一（train-v3 で学習、calibration で比較）
seed       同一（0/1/2）
計算予算   同一（epochs / batch / lr / 最大系列長）
手続き     同一（同じ harness、同じ上書き条件、同じ指標）
```

違うのは**トークナイザと符号化器だけ**である。

## calibration だけで選ぶ

凍結（PhaseA）は封印済み。internal_test は release gate であって
方式選択には使わない。blind は HOLD。
選択に使ってよいのは calibration（1187 件）だけである。

## oracle@k を必ず見る

gold が top-k に居ないなら候補生成の問題、居るのに top1 で
選べないなら ranker の問題。**この区別なしにモデルを触らない。**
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

from kotowake.models.candidate_pool import build_lexicon
from kotowake.models.morphology_encoder import (
    MorphologyEncoder,
    MorphologyEncoderConfig,
    MorphologyVocabulary,
)
from kotowake.models.predicate_matcher import PredicateMatcher
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.p4_100 import evaluate_arm, generate_candidates
from kotowake.v2.p4_100.arms import ConservativeArm, bert_arm, morphology_arm
from kotowake.v2.p4_100.scorers import OracleScorer, RuleOnlyScorer

BERT = "cl-tohoku/bert-base-japanese"

# 両者に同じ予算を与える。片方だけ長く回せば比較にならない。
BUDGET = {"epochs": 3, "batch_size": 24, "lr": 2e-5, "max_len": 96}


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def training_pairs(rows: list[dict]) -> list[tuple[str, str]]:
    """(自然文, gold JIR) の対。候補ではなく gold を正例にする。"""
    out = []
    for record in rows:
        text = str(record.get("input", ""))
        gold = str(record.get("target_jir", ""))
        if text and gold:
            out.append((text, gold))
    return out


def train_bi_encoder(model, encode, pairs, seed: int, device: str):
    """A と B で共通の訓練ループ。予算も手続きも同じにする。"""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=BUDGET["lr"], weight_decay=0.01
    )
    model.train()
    for _epoch in range(BUDGET["epochs"]):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for start in range(0, len(order), BUDGET["batch_size"]):
            batch = [pairs[i] for i in order[start : start + BUDGET["batch_size"]]]
            if len(batch) < 2:
                continue
            query_ids, query_mask = encode([t for t, _g in batch])
            cand_ids, cand_mask = encode([g for _t, g in batch])
            optimiser.zero_grad()
            loss = model(
                query_ids.to(device), query_mask.to(device),
                cand_ids.to(device), cand_mask.to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
    return model.eval()


def main() -> int:
    ap = argparse.ArgumentParser(description="P4-100 A/B comparison")
    ap.add_argument("--train", default="examples/v2_corpus_train_v3.jsonl")
    ap.add_argument(
        "--calibration",
        default="examples/evaluation_v2/20260801-v2/calibration.v2.jsonl",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=0, help="calibration の先頭 N 件")
    ap.add_argument("--max-candidates", type=int, default=16)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows = load_rows(Path(args.train))
    rows = load_rows(Path(args.calibration))
    if args.limit:
        rows = rows[: args.limit]

    lexicon = build_lexicon([args.train])

    # 候補集合は一度だけ作り、両 arm で使い回す。ここが同一でなければ比較にならない。
    candidate_sets = []
    for record in rows:
        sentence = str(record["input"])
        try:
            rule_jir = natural_to_jir(sentence)
        except Exception:
            rule_jir = ""
        candidate_sets.append(
            generate_candidates(
                str(record.get("id", "")), sentence, rule_jir, lexicon,
                max_candidates=args.max_candidates,
            )
        )

    sizes = [len(cs.candidates) for cs in candidate_sets]
    header = [
        f"device      : {device}",
        f"train       : {len(train_rows)} 件（{args.train}）",
        f"calibration : {len(rows)} 件（{args.calibration}）",
        f"語彙        : {len(lexicon)}",
        f"候補数      : 平均 {statistics.mean(sizes):.1f} / 最大 {max(sizes)}",
        f"予算        : {BUDGET}",
        "",
    ]
    print("\n".join(header))

    lines = list(header)

    # 基準線と上限。seed に依らないので一度だけ測る。
    baseline = evaluate_arm("rule-only", rows, candidate_sets, RuleOnlyScorer())
    print(baseline.render())
    lines += [baseline.render(), ""]

    reachable = sum(
        1
        for record, cs in zip(rows, candidate_sets)
        if any(
            _matches(str(record["target_jir"]), jir) for jir in cs.jirs
        )
    )
    ceiling = f"候補集合の gold 到達率: {reachable}/{len(rows)} = {reachable/len(rows):.1%}   ← 上限"
    print(ceiling)
    lines += [ceiling, ""]

    pairs = training_pairs(train_rows)
    results: dict[str, list] = {"A": [], "B": []}

    for seed in args.seeds:
        # ---- A: 形態素 + 小型 encoder
        vocabulary = MorphologyVocabulary.build(
            [t for t, _g in pairs] + [g for _t, g in pairs]
        )
        model_a = MorphologyEncoder(
            MorphologyEncoderConfig(vocab_size=len(vocabulary))
        ).to(device)

        def encode_a(texts: list[str]):
            ids = torch.tensor(
                [vocabulary.encode(t, BUDGET["max_len"]) for t in texts]
            )
            return ids, ids != vocabulary.PAD

        model_a = train_bi_encoder(model_a, encode_a, pairs, seed, device)
        arm_a = ConservativeArm(
            morphology_arm(model_a, vocabulary, device, max_len=BUDGET["max_len"])
        )
        metrics_a = evaluate_arm(
            f"A seed{seed}", rows, candidate_sets, arm_a
        )
        results["A"].append(metrics_a)
        print(metrics_a.render())
        lines.append(metrics_a.render())
        del model_a
        torch.cuda.empty_cache()

        # ---- B: 日本語 BERT
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(BERT)
        model_b = PredicateMatcher(BERT).to(device)

        def encode_b(texts: list[str]):
            batch = tokenizer(
                texts, padding="max_length", truncation=True,
                max_length=BUDGET["max_len"], return_tensors="pt",
            )
            return batch["input_ids"], batch["attention_mask"].bool()

        model_b = train_bi_encoder(model_b, encode_b, pairs, seed, device)
        arm_b = ConservativeArm(
            bert_arm(model_b, tokenizer, device, max_len=BUDGET["max_len"])
        )
        metrics_b = evaluate_arm(
            f"B seed{seed}", rows, candidate_sets, arm_b
        )
        results["B"].append(metrics_b)
        print(metrics_b.render())
        lines.append(metrics_b.render())
        del model_b
        torch.cuda.empty_cache()

    lines += ["", "=" * 70, "まとめ", "=" * 70]
    lines.append(f"規則層のみ: {baseline.top1_content_match:.1%}")
    for key, label in (("A", "A 形態素+小型"), ("B", "B 日本語BERT")):
        matches = [m.top1_content_match for m in results[key]]
        broke = [m.broke for m in results[key]]
        fixed = [m.fixed for m in results[key]]
        lines.append(
            f"{label}: 平均 {statistics.mean(matches):.1%}"
            f"  分散 {statistics.pstdev(matches) if len(matches) > 1 else 0:.4f}"
            f"  fix {fixed}  break {broke}"
        )

    all_broke = [m.broke for key in results for m in results[key]]
    passes = [
        key
        for key in results
        if results[key]
        and all(m.broke == 0 for m in results[key])
        and all(
            m.top1_content_match > baseline.top1_content_match
            for m in results[key]
        )
        and any(m.fixed > 0 for m in results[key])
    ]
    lines += [
        "",
        f"破壊件数の合計: {sum(all_broke)}",
        "selection へ進める方式: " + (", ".join(passes) if passes else "**なし → rule-only を維持**"),
    ]

    text = "\n".join(lines)
    print("\n".join(lines[-8:]))
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


def _matches(gold: str, candidate: str) -> bool:
    from kotowake.evaluation.v2 import evaluate_jir_prediction

    try:
        return bool(evaluate_jir_prediction(gold, candidate).content_match)
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
