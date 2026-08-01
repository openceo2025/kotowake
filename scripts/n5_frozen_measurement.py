"""N5 — 凍結セットを一度だけ測る（現在は消費済みのため封印）。

    python3 scripts/n5_frozen_measurement.py --report docs/reports/n5-frozen.txt

## この測定の性質

**凍結は最終測定専用である。** AGENTS.md §19.1:

```text
Treat examples/v2_eval_phaseA.jsonl as immutable frozen evaluation data.
Do not mine its gold JIR, predicates, roles, or failure cases for prompts,
rules, dictionaries, or training data.
```

したがってこの台本は**集計しか出さない**。個別の失敗例を印字しない。
出さなければ、還流させようがない。誤りの分析は
`v2_corpus_dev` と `v2_dev_v3` で行う。

## 構成は固定済み

dev 上で決めた値をそのまま使い、この測定のために調整しない。

```text
規則層      : 現行（複合助詞・敬称・ゼロ代名詞の修正込み）
分類器      : softmax、閾値 0.5      （N4 で dev 上に決定）
照合器      : 絶対コサイン、閾値 0.98（N6 で dev 上に決定、全 seed で破壊 0）
候補集合    : 規則層の出力 + train の gold 語彙（形態素は使わない）
コーパス    : examples/v2_corpus_train_v1.jsonl
seed        : 0 / 1 / 2
```

## 三つを一度に測る

dev では分類器 11.3%、照合器 10.5% で決着していない。
凍結を二度測ることはできないので、同じ実行で three arms を出す。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

SELECTOR_THRESHOLD = 0.5   # N4 で dev 上に決定
MATCHER_THRESHOLD = 0.98   # N6 で dev 上に決定
CANONICAL_SEAL = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "reports"
    / "v2-eval-phaseA-seal.json"
)
EXPECTED_FROZEN_SHA256 = (
    "c715a0e09d603f7e6ea38513a699692e825e0d33d86af8af64d6ca71dbba6865"
)


def sealed_measurement_error() -> str:
    """Return the fail-closed reason this historical evaluator cannot run."""

    if not CANONICAL_SEAL.is_file():
        return f"required canonical seal is missing: {CANONICAL_SEAL}"
    try:
        seal = json.loads(CANONICAL_SEAL.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"canonical seal is unreadable or malformed: {type(exc).__name__}"
    if seal.get("dataset_id") != "v2_eval_phaseA":
        return "canonical seal has the wrong dataset_id"
    if seal.get("dataset_sha256") != EXPECTED_FROZEN_SHA256:
        return "canonical seal has the wrong dataset commitment"
    if seal.get("state") != "consumed":
        return "canonical seal does not contain the consumed receipt"
    return "v2_eval_phaseA is sealed and already consumed"


def rule_layer_outputs(rows: list[dict]) -> list[str]:
    from kotowake.nlp.converter import natural_to_jir

    out = []
    for record in rows:
        try:
            out.append(natural_to_jir(str(record["input"])))
        except Exception:
            out.append("")
    return out


def score(rows: list[dict], predictions: list[str]) -> dict:
    from kotowake.evaluation.v2 import evaluate_jir_prediction

    matched = 0
    role_f1 = 0.0
    for record, predicted in zip(rows, predictions):
        try:
            scores = evaluate_jir_prediction(str(record["target_jir"]), predicted)
            matched += bool(scores.content_match)
            role_f1 += scores.role_f1
        except Exception:
            pass
    return {
        "content_match": matched / max(len(rows), 1),
        "role_f1": role_f1 / max(len(rows), 1),
        "matched": matched,
    }


def run_selector(checkpoint: Path, rows, rule_jirs, device) -> list[str]:
    import torch
    from transformers import AutoTokenizer

    from kotowake.models.predicate_selector import BertPredicateSelector
    from kotowake.models.repair import RepairProposal

    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    labels = blob["labels"]
    model = BertPredicateSelector(blob["model_name"], len(labels)).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(blob["model_name"])

    out = []
    with torch.no_grad():
        for record, rule_jir in zip(rows, rule_jirs):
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
                probability = torch.softmax(
                    model(
                        sent["input_ids"].to(device),
                        sent["attention_mask"].bool().to(device),
                        rule["input_ids"].to(device),
                        rule["attention_mask"].bool().to(device),
                    ),
                    dim=-1,
                )
                best = probability.argmax(dim=-1)
                repairs = [
                    RepairProposal(
                        original=original,
                        replacement=labels[index],
                        confidence=float(probability[row, index]),
                    )
                    for row, (original, index) in enumerate(zip(preds, best.tolist()))
                ]
            out.append(pick(rule_jir, repairs, SELECTOR_THRESHOLD, record))
    del model
    torch.cuda.empty_cache()
    return out


def run_matcher(checkpoint: Path, rows, rule_jirs, device) -> list[str]:
    import torch
    from transformers import AutoTokenizer

    from kotowake.models.candidate_pool import candidate_pool, predicates_in
    from kotowake.models.predicate_matcher import PredicateMatcher
    from kotowake.models.repair import RepairProposal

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

    with torch.no_grad():
        vocabulary_batch = encode(lexicon, 12)
        vocabulary_vectors = model.encode(
            vocabulary_batch["input_ids"].to(device),
            vocabulary_batch["attention_mask"].bool().to(device),
        )
    index_of = {name: i for i, name in enumerate(lexicon)}

    out = []
    with torch.no_grad():
        for record, rule_jir in zip(rows, rule_jirs):
            sentence = str(record["input"])
            # 候補集合は gold を見ない。語彙は train 由来。
            pool = candidate_pool(
                rule_jir, sentence, lexicon, include_morphology=False
            )
            preds = predicates_in(rule_jir)
            repairs: list[RepairProposal] = []
            if preds and pool:
                fresh = [p for p in pool if p not in index_of]
                if fresh:
                    fresh_batch = encode(fresh, 12)
                    fresh_vectors = model.encode(
                        fresh_batch["input_ids"].to(device),
                        fresh_batch["attention_mask"].bool().to(device),
                    )
                    vectors = torch.cat([vocabulary_vectors, fresh_vectors])
                    names = list(lexicon) + fresh
                else:
                    vectors = vocabulary_vectors
                    names = list(lexicon)
                keep = [names.index(p) for p in pool if p in names]
                pool_vectors = vectors[keep]
                pool_names = [names[i] for i in keep]

                query = encode([f"{sentence} [SEP] {p}" for p in preds], 96)
                query_vectors = model.encode(
                    query["input_ids"].to(device),
                    query["attention_mask"].bool().to(device),
                )
                similarity = query_vectors @ pool_vectors.T
                best = similarity.argmax(dim=-1)
                repairs = [
                    RepairProposal(
                        original=original,
                        replacement=pool_names[index],
                        # 絶対コサイン。softmax も margin も使わない（N6）。
                        confidence=float(similarity[row, index]),
                    )
                    for row, (original, index) in enumerate(zip(preds, best.tolist()))
                ]
            out.append(pick(rule_jir, repairs, MATCHER_THRESHOLD, record))
    del model
    torch.cuda.empty_cache()
    return out


def pick(rule_jir: str, repairs, threshold: float, record) -> str:
    """ranker に決めさせる。規則層を先頭に置き、同点なら規則層が勝つ。"""
    from kotowake.models.repair import build_candidates
    from kotowake.v2.ranker import Candidate, CandidateSet, rank_candidate_set

    built = build_candidates(rule_jir, repairs, rule_confidence=threshold)
    result = rank_candidate_set(
        CandidateSet(
            example_id=str(record.get("id", "")),
            input=str(record["input"]),
            candidates=tuple(
                Candidate(candidate_id=cid, jir=jir, model_score=s)
                for cid, jir, s in built
            ),
            expected_jir="",  # 推論時に gold は無い
        )
    )
    return result.best.jir if result.best else rule_jir


def main() -> int:
    # This check is intentionally before argparse, torch, transformers, model
    # classes, or frozen bytes.  There is no CLI flag that can redirect or
    # disable the canonical consumed receipt.
    print(sealed_measurement_error(), file=sys.stderr)
    return 2

    # Historical implementation below is retained as an audit record only.
    # The canonical seal above makes it unreachable.
    import torch
    from kotowake.evaluation.v2 import evaluate_jir_prediction

    ap = argparse.ArgumentParser(description="N5: measure frozen once")
    ap.add_argument("--frozen", default="examples/v2_eval_phaseA.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--selector", default="checkpoints/selector_production.pt")
    ap.add_argument("--matcher", default="checkpoints/matcher_production.pt")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [
        json.loads(x)
        for x in Path(args.frozen).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    rule_jirs = rule_layer_outputs(rows)
    baseline = score(rows, rule_jirs)

    arms: dict[str, list[dict]] = {"分類器": [], "照合器": []}
    counts: dict[str, list[tuple[int, int]]] = {"分類器": [], "照合器": []}

    for seed in args.seeds:
        for name, runner, checkpoint in (
            ("分類器", run_selector, f"{args.selector}.{seed}"),
            ("照合器", run_matcher, f"{args.matcher}.{seed}"),
        ):
            path = Path(checkpoint)
            if not path.exists():
                print(f"{path} が無い。飛ばす", file=sys.stderr)
                continue
            predictions = runner(path, rows, rule_jirs, device)
            result = score(rows, predictions)
            arms[name].append(result)
            fixed = broke = 0
            for record, before, after in zip(rows, rule_jirs, predictions):
                gold = str(record["target_jir"])
                was = bool(evaluate_jir_prediction(gold, before).content_match)
                now = bool(evaluate_jir_prediction(gold, after).content_match)
                fixed += now and not was
                broke += was and not now
            counts[name].append((fixed, broke))
            print(
                f"seed {seed} {name}: content_match {result['content_match']:.1%} "
                f"直し {fixed} 壊し {broke}"
            )

    lines = [
        "",
        "=" * 70,
        "N5 — 凍結セットの測定（一度だけ）",
        "=" * 70,
        f"対象        : {args.frozen}  {len(rows)} 件",
        f"seed        : {args.seeds}",
        f"分類器の閾値: {SELECTOR_THRESHOLD}（N4 で dev 上に決定）",
        f"照合器の閾値: {MATCHER_THRESHOLD}（N6 で dev 上に決定）",
        "",
        f"規則層のみ  : {baseline['matched']}/{len(rows)} = "
        f"{baseline['content_match']:.1%}   role_f1 {baseline['role_f1']:.3f}",
        "",
    ]
    for name in arms:
        if not arms[name]:
            lines.append(f"{name}: チェックポイントが無く未測定")
            continue
        matches = [r["content_match"] for r in arms[name]]
        roles = [r["role_f1"] for r in arms[name]]
        fixed = [c[0] for c in counts[name]]
        broke = [c[1] for c in counts[name]]
        lines += [
            f"{name}:",
            f"  content_match : 平均 {statistics.mean(matches):.1%}"
            f"  標準偏差 {statistics.pstdev(matches) if len(matches) > 1 else 0:.4f}"
            f"   [{' '.join(f'{v:.1%}' for v in matches)}]",
            f"  role_f1       : 平均 {statistics.mean(roles):.3f}"
            f"   [{' '.join(f'{v:.3f}' for v in roles)}]",
            f"  規則層との差  : {statistics.mean(matches) - baseline['content_match']:+.1%}",
            f"  直し / 壊し   : {fixed} / {broke}",
            "",
        ]

    all_broke = [b for name in counts for b in [c[1] for c in counts[name]]]
    lines += [
        f"破壊件数の合計: {sum(all_broke)}",
        "判定: " + (
            "破壊 0 の必須条件を満たす" if sum(all_broke) == 0
            else "**破壊が出た**"
        ),
        "",
        "この測定は一度きりである。個別の失敗例は出さない（AGENTS.md §19.1）。",
    ]
    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
