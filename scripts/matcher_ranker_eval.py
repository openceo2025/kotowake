"""照合器を ranker に繋いで測る（指示 6 の本実装）。

    python3 scripts/matcher_ranker_eval.py --seeds 0 1 2

## 分類器版との違い

N4 では分類器（`predicate_selector`）を ranker に繋いだ。
出力層が訓練時のラベルに固定されているので、候補集合という概念が無い。

照合器は候補集合を実行時に受け取る。したがって測るべきものが増える。

```text
gold 到達率   候補集合に gold が入っているか。**これが上限**
top-1 / top-5 その候補集合の中で正しいものを選べるか
content_match ranker を通した最終指標
破壊件数      規則層が正しかったものを壊していないか
```

候補集合は `models/candidate_pool` が組み、**評価対象の gold を見ない**。
語彙は train の gold から作る（`build_lexicon` が dev/frozen を拒否する）。

## 規則層を押しのけない

N4 と同じ。修復案は候補として足すだけで、採否は ranker が決める。
確信度が閾値を下回れば規則層が残る。閾値は N4 で決めた 0.5 を動かさない。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.models.candidate_pool import candidate_pool, predicates_in
from kotowake.models.predicate_matcher import PredicateMatcher
from kotowake.models.repair import RepairProposal, build_candidates
from kotowake.v2.ranker import Candidate, CandidateSet, rank_candidate_set

# 確信度の作り方を dev 上で三通り比べ、**1 位の生のコサイン類似度**に決めた。
#
# 1. softmax（N4 の分類器と同じ作り）— 使えない。
#    候補が 167 件あると最大でも 0.017 にしかならず（一様が 1/167 = 0.006）、
#    温度も 1.038 しか学習されない。閾値 0.05 でも通過率 0%、
#    つまり提案が一件も採用されない。
#
# 2. 1 位と 2 位の差 — 使えない。良い修復と悪い修復を分離しない。
#    閾値を 0 から 0.01 へ上げると修正が 11 → 0 に落ちるのに、
#    破壊は 2 → 1 しか減らない。語彙に近義語が多いので、
#    **正しいときほど 2 位が僅差**になり、margin が小さく出る。
#
# 3. 1 位の絶対値 — これを採る。dev で 22 件直して 0 件壊す。
#
# 閾値は**全 seed で**掃引して決める。一つの seed で決めた値は移らない。
# seed 0 だけを見て 0.95 に決めたところ、seed 2 で 2 件壊した。
#
#   閾値    content_match  直し  各 seed の壊し
#   0.93    10.1%          62    [0 3 3]   ×
#   0.95    10.4%          62    [0 0 2]   ×
#   0.97    10.5%          62    [0 0 0]   ○
#   0.98    10.5%          62    [0 0 0]   ○
#   0.995   10.5%          62    [0 0 0]   ○
#
# 0.97 以上が安全な平坦部で、上げても利得は減らない。
# 境界すれすれを避けて一段内側を取る。
DEFAULT_THRESHOLD = 0.98
DEFAULT_CONFIDENCE_MODE = "absolute"

# 文の形態素から候補を作ると **下がる**（dev で 8.1% → 7.2%、破壊 2 → 3）。
# 複合名詞の切り出しが雑音を持ち込み、gold 到達率は 83.7% → 85.8% と
# 上がるのに、選択が難しくなって差し引き損になる。既定で使わない。
DEFAULT_INCLUDE_MORPHOLOGY = False


def evaluate_one(
    checkpoint: Path,
    dev_docs,
    threshold: float,
    device: str,
    *,
    include_morphology: bool = DEFAULT_INCLUDE_MORPHOLOGY,
    confidence_mode: str = DEFAULT_CONFIDENCE_MODE,
) -> dict:
    from transformers import AutoTokenizer

    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    model = PredicateMatcher(blob["model_name"]).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(blob["model_name"])
    lexicon = tuple(blob["lexicon"])

    def encode(texts, length):
        return tokenizer(
            list(texts), padding="max_length", truncation=True,
            max_length=length, return_tensors="pt",
        )

    # 語彙側は一度だけ符号化して使い回す
    vocabulary_batch = encode(lexicon, 12)
    with torch.no_grad():
        vocabulary_vectors = model.encode(
            vocabulary_batch["input_ids"].to(device),
            vocabulary_batch["attention_mask"].bool().to(device),
        )
    vocabulary_index = {name: i for i, name in enumerate(lexicon)}

    reachable = top1 = top5 = pairs = 0
    matched = fixed = broke = baseline = 0
    documents = 0

    with torch.no_grad():
        for record in dev_docs:
            rule_jir = str((record.get("metadata") or {}).get("rule_jir", ""))
            if not rule_jir:
                continue
            documents += 1
            sentence = str(record["input"])
            gold = str(record["target_jir"])
            was = bool(evaluate_jir_prediction(gold, rule_jir).content_match)
            baseline += was

            pool = candidate_pool(
                rule_jir, sentence, lexicon, include_morphology=include_morphology
            )
            gold_predicates = predicates_in(gold)
            rule_predicates = predicates_in(rule_jir)

            # 候補集合に gold が入っているか（上限）
            if gold_predicates and all(p in pool for p in gold_predicates):
                reachable += 1

            repairs: list[RepairProposal] = []
            if rule_predicates and pool:
                # 未知語を含みうるので、語彙に無いものはその場で符号化する
                fresh = [p for p in pool if p not in vocabulary_index]
                if fresh:
                    fresh_batch = encode(fresh, 12)
                    fresh_vectors = model.encode(
                        fresh_batch["input_ids"].to(device),
                        fresh_batch["attention_mask"].bool().to(device),
                    )
                    all_vectors = torch.cat([vocabulary_vectors, fresh_vectors])
                    names = list(lexicon) + fresh
                else:
                    all_vectors = vocabulary_vectors
                    names = list(lexicon)
                keep = [names.index(p) for p in pool if p in names]
                pool_vectors = all_vectors[keep]
                pool_names = [names[i] for i in keep]

                query_batch = encode(
                    [f"{sentence} [SEP] {p}" for p in rule_predicates], 96
                )
                query_vectors = model.encode(
                    query_batch["input_ids"].to(device),
                    query_batch["attention_mask"].bool().to(device),
                )
                # 生のコサイン類似度。softmax にすると候補数で潰れる。
                similarity = query_vectors @ pool_vectors.T
                order = similarity.argsort(dim=-1, descending=True)
                best = order[:, 0]

                for row, (original, index) in enumerate(
                    zip(rule_predicates, best.tolist())
                ):
                    top = float(similarity[row, order[row, 0]])
                    runner_up = (
                        float(similarity[row, order[row, 1]])
                        if similarity.size(1) > 1
                        else -1.0
                    )
                    repairs.append(
                        RepairProposal(
                            original=original,
                            replacement=pool_names[index],
                            confidence=(
                                top if confidence_mode == "absolute" else top - runner_up
                            ),
                        )
                    )
                # 述語単位の当たり（gold と規則層が食い違う対だけ数える）
                for row, original in enumerate(rule_predicates):
                    if row >= len(gold_predicates):
                        break
                    want = gold_predicates[row]
                    if want == original:
                        continue
                    pairs += 1
                    ranked = [pool_names[i] for i in order[row][:5].tolist()]
                    top1 += ranked[0] == want
                    top5 += want in ranked

            built = build_candidates(rule_jir, repairs, rule_confidence=threshold)
            result = rank_candidate_set(
                CandidateSet(
                    example_id=str(record.get("id", "")),
                    input=sentence,
                    candidates=tuple(
                        Candidate(candidate_id=cid, jir=jir, model_score=score)
                        for cid, jir, score in built
                    ),
                    expected_jir="",  # 推論時に gold は無い
                )
            )
            chosen = result.best.jir if result.best else rule_jir
            now = bool(evaluate_jir_prediction(gold, chosen).content_match)
            matched += now
            fixed += now and not was
            broke += was and not now

    del model
    torch.cuda.empty_cache()
    return {
        "documents": documents,
        "gold_reachable": reachable / max(documents, 1),
        "top1": top1 / max(pairs, 1),
        "top5": top5 / max(pairs, 1),
        "pairs": pairs,
        "baseline": baseline / max(documents, 1),
        "content_match": matched / max(documents, 1),
        "fixed": fixed,
        "broke": broke,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Matcher into the ranker")
    ap.add_argument("--dev", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--checkpoint", default="checkpoints/matcher_production.pt")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument(
        "--sweep",
        action="store_true",
        help="閾値を掃引する。dev で決めてから凍結を測ること",
    )
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev_docs = [
        json.loads(x)
        for x in Path(args.dev).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    if args.sweep:
        # **全 seed で掃引する。** 一つの seed で決めた閾値は他へ移らない。
        # seed 0 だけで 0.95 に決めたところ、seed 2 で 2 件壊した。
        lines = [f"閾値の掃引（1 位の絶対コサイン、語彙のみ、seed {args.seeds}）:"]
        lines.append(
            f"  {'閾値':<8}{'content_match 平均':<20}{'直し 合計':<12}"
            f"{'壊し 最大':<12}{'各 seed の壊し'}"
        )
        for threshold in (0.93, 0.95, 0.97, 0.98, 0.99, 0.995):
            per_seed = []
            for seed in args.seeds:
                path = Path(f"{args.checkpoint}.{seed}")
                if not path.exists():
                    path = Path(args.checkpoint)
                per_seed.append(
                    evaluate_one(
                        path, dev_docs, threshold, device,
                        include_morphology=False,
                        confidence_mode="absolute",
                    )
                )
            mean_match = statistics.mean(s["content_match"] for s in per_seed)
            total_fixed = sum(s["fixed"] for s in per_seed)
            worst_broke = max(s["broke"] for s in per_seed)
            broke_list = " ".join(str(s["broke"]) for s in per_seed)
            mark = "○" if worst_broke == 0 else "×"
            lines.append(
                f"  {threshold:<8}{mean_match:<20.1%}{total_fixed:<12}"
                f"{mark} {worst_broke:<10}[{broke_list}]"
            )
        text = "\n".join(lines)
        print(text)
        if args.report:
            Path(args.report).write_text(text + "\n", encoding="utf-8")
        return 0

    results = []
    for seed in args.seeds:
        path = Path(f"{args.checkpoint}.{seed}")
        if not path.exists():
            path = Path(args.checkpoint)
        scores = evaluate_one(
            path,
            dev_docs,
            args.threshold,
            device,
            include_morphology=DEFAULT_INCLUDE_MORPHOLOGY,
            confidence_mode=DEFAULT_CONFIDENCE_MODE,
        )
        results.append(scores)
        print(
            f"seed {seed}: content_match {scores['content_match']:.1%} "
            f"(規則層のみ {scores['baseline']:.1%}) "
            f"top-1 {scores['top1']:.1%} top-5 {scores['top5']:.1%} "
            f"直し {scores['fixed']} 壊し {scores['broke']}"
        )

    lines = [
        "",
        "=" * 68,
        f"照合器 → ranker（seed {args.seeds}、閾値 {args.threshold}、dev 変更なし）",
        "=" * 68,
        f"文書数            : {results[0]['documents']}",
        f"食い違う述語対    : {results[0]['pairs']}",
        f"候補集合の gold 到達率: {results[0]['gold_reachable']:.1%}"
        "   ← 上限。gold を見ずに組んだ候補に答えが入っている割合",
        f"規則層のみ        : {results[0]['baseline']:.1%}",
        "",
    ]
    for metric, fmt in (
        ("content_match", "{:.1%}"),
        ("top1", "{:.1%}"),
        ("top5", "{:.1%}"),
        ("fixed", "{:.0f}"),
        ("broke", "{:.0f}"),
    ):
        values = [r[metric] for r in results]
        mean = statistics.mean(values)
        spread = statistics.pstdev(values) if len(values) > 1 else 0.0
        shown = " ".join(fmt.format(v) for v in values)
        lines.append(
            f"{metric:<14}: 平均 {fmt.format(mean)}  分散 {spread:.4f}   [{shown}]"
        )

    broke_total = sum(r["broke"] for r in results)
    lines += [
        "",
        f"破壊件数の合計: {broke_total}",
        "判定: " + ("破壊 0 の必須条件を満たす" if broke_total == 0 else "**破壊が出た**"),
    ]
    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
