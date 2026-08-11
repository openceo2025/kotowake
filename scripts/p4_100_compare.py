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
from kotowake.v2.dataset_roles import (
    assert_lexicon_came_from,
    require_distinct,
    require_policy,
    require_row_contract,
)
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100 import evaluate_arm, generate_typed_candidates
from kotowake.v2.p4_100.harness import PreflightError, preflight_logic_results
from kotowake.v2.p4_100.arms import ConservativeArm, bert_arm, morphology_arm
from kotowake.v2.p4_100.ni_gate import NiSelectionGate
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
    # パスではなく policy 名を受け取る。
    ap.add_argument("--train-policy", default="train-active-v7-rolecov")
    ap.add_argument("--calibration-policy", default="calibration-20260806-v4")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=0, help="calibration の先頭 N 件")
    ap.add_argument("--max-candidates", type=int, default=16)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    # ---- 契約。**データ読込・語彙構築・CUDA 初期化・訓練より前に**落とす。
    #
    # policy 名から解決する。パスを引数で受け取らない（受け取れば
    # policy を迂回して偽 manifest を指せる）。
    #
    # 自己署名だけでは足りない。偽データに合わせて manifest を作り直し、
    # 正しく再署名すれば通ってしまう。policy に固定した commitment と
    # 突き合わせて初めて封鎖になる。
    train_policy = resolve(args.train_policy)
    calibration_policy = resolve(args.calibration_policy)
    train_path = train_policy.resolved_dataset()
    calibration_path = calibration_policy.resolved_dataset()

    require_distinct(train_path, calibration_path)
    train_evidence = require_policy(train_policy)
    calibration_evidence = require_policy(calibration_policy)
    require_row_contract(
        calibration_path,
        corpus_tier="evaluation_only",
        eval_split="calibration",
        review_status="approved",
    )

    # 語彙構築にも hash を渡す。ここを素通しにすると、契約が
    # CLI の飾りになる（実際の読込経路は build_lexicon である）。
    lexicon = build_lexicon(
        [train_path],
        boundary=train_policy.resolved_boundary(),
        expected_dataset_id=train_policy.dataset_id,
    )
    # 語彙が訓練元だけから作られたことを、共有の有無ではなく出所で確かめる。
    assert_lexicon_came_from(lexicon, train_path)

    # ---- preflight。保存済み logic_result が使えることを、実験の前に確かめる。
    rows = load_rows(calibration_path)
    try:
        preflight_logic_results(rows)
    except PreflightError as exc:
        print(f"preflight に失敗した。実験を開始しない: {exc}", file=sys.stderr)
        return 2

    # ---- ここから先はデータと計算資源に触れてよい。
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows = load_rows(train_path)
    if args.limit:
        rows = rows[: args.limit]

    # 候補集合は一度だけ作り、両 arm で使い回す。ここが同一でなければ比較にならない。
    candidate_sets = []
    ni_gate = NiSelectionGate()
    for record in rows:
        sentence = str(record["input"])
        try:
            rule_jir = natural_to_jir(sentence)
        except Exception:
            rule_jir = ""
        candidate_sets.append(
            generate_typed_candidates(
                str(record.get("id", "")), sentence, rule_jir,
                max_candidates=args.max_candidates, gate=ni_gate,
            )
        )

    sizes = [len(cs.candidates) for cs in candidate_sets]
    header = [
        f"device      : {device}",
        f"train       : {len(train_rows)} 件（policy {train_policy.name}"
        f" / sha256 {train_evidence.sha256[:12]}…）",
        f"calibration : {len(rows)} 件（policy {calibration_policy.name}"
        f" / sha256 {calibration_evidence.sha256[:12]}…）",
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
    results: dict[str, list] = {"A": [], "B": [], "A_ungated": [], "B_ungated": []}
    gates: dict[str, list] = {"A": [], "B": []}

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
        raw_a = morphology_arm(model_a, vocabulary, device, max_len=BUDGET["max_len"])
        # 診断用（ゲート無し）と出荷用（ゲート有り）を分けて測る。
        # ゲートが全件で閉じるなら、出荷用の数字は NN の能力を含まない。
        ungated_a = evaluate_arm(f"A seed{seed} ungated", rows, candidate_sets, raw_a)
        arm_a = ConservativeArm(raw_a)
        metrics_a = evaluate_arm(f"A seed{seed}", rows, candidate_sets, arm_a)
        results["A"].append(metrics_a)
        results["A_ungated"].append(ungated_a)
        gates["A"].append((arm_a.gate_open_count, dict(arm_a.close_reasons)))
        block = _render_pair(metrics_a, ungated_a, arm_a)
        print(block)
        lines.append(block)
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
        raw_b = bert_arm(model_b, tokenizer, device, max_len=BUDGET["max_len"])
        ungated_b = evaluate_arm(f"B seed{seed} ungated", rows, candidate_sets, raw_b)
        arm_b = ConservativeArm(raw_b)
        metrics_b = evaluate_arm(f"B seed{seed}", rows, candidate_sets, arm_b)
        results["B"].append(metrics_b)
        results["B_ungated"].append(ungated_b)
        gates["B"].append((arm_b.gate_open_count, dict(arm_b.close_reasons)))
        block = _render_pair(metrics_b, ungated_b, arm_b)
        print(block)
        lines.append(block)
        del model_b
        torch.cuda.empty_cache()

    lines += ["", "=" * 70, "まとめ（指標を分離して報告する）", "=" * 70]
    lines.append(f"1. 規則層の正解率        : {baseline.top1_content_match:.1%}")
    lines.append(
        "2. 候補集合の oracle@k   : "
        + "  ".join(f"@{k} {v:.1%}" for k, v in sorted(baseline.oracle_at.items()))
        + "   ← scorer に依らない"
    )

    total_open = sum(open_count for key in gates for open_count, _r in gates[key])
    lines += ["", "3. ゲートの開閉:"]
    for key, label in (("A", "A"), ("B", "B")):
        for index, (open_count, reasons) in enumerate(gates[key]):
            closed = len(rows) - open_count
            lines.append(
                f"   {label} seed{index}: 開 {open_count} / 閉 {closed}"
                f"（{closed/len(rows):.1%} が規則層を強制採用）"
            )
            for reason, n in reasons.items():
                lines.append(f"      閉じた理由: {reason} {n} 件")

    lines += ["", "4. ゲート無し（診断用 ranker 成績） / ゲート有り（出荷用）:"]
    for key, label in (("A", "A 形態素+小型"), ("B", "B 日本語BERT")):
        ungated = [m.top1_content_match for m in results[f"{key}_ungated"]]
        gated = [m.top1_content_match for m in results[key]]
        lines.append(
            f"   {label}: ゲート無し 平均 {statistics.mean(ungated):.1%}"
            f"   ゲート有り 平均 {statistics.mean(gated):.1%}"
        )
        lines.append(
            f"      fix {[m.fixed for m in results[key]]}"
            f"  break {[m.broke for m in results[key]]}"
            f"  分散 {statistics.pstdev(gated) if len(gated) > 1 else 0:.4f}"
        )

    all_broke = [m.broke for key in ("A", "B") for m in results[key]]
    passes = [
        key
        for key in ("A", "B")
        if results[key]
        and all(m.broke == 0 for m in results[key])
        and all(
            m.top1_content_match > baseline.top1_content_match
            for m in results[key]
        )
        and any(m.fixed > 0 for m in results[key])
    ]
    lines += ["", f"破壊件数の合計: {sum(all_broke)}"]

    if total_open == 0:
        lines.append(
            "**全件でゲートが閉じた。A/B の能力は未測定である。**"
            "「同等」ではない。NN の採点は一度も採用されていない。"
        )
    lines.append(
        "selection へ進める方式: "
        + (", ".join(passes) if passes else "**なし → rule_only を維持**")
    )

    text = "\n".join(lines)
    print("\n".join(lines[-8:]))
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


def _render_pair(gated, ungated, arm) -> str:
    """出荷用とゲート無しを並べる。ゲートの開閉も添える。

    出荷用の数字だけを見ると、ゲートが閉じているとき「NN が何もしない」
    ことを「NN と規則層が同等」と読み違える。
    """
    closed = gated.examples - arm.gate_open_count
    return "\n".join(
        [
            gated.render(),
            f"  ゲート                  : 開 {arm.gate_open_count} / 閉 {closed}",
            f"  ゲート無しの top1       : {ungated.top1_content_match:.1%}"
            f"（診断用。出荷はしない）",
        ]
    )


def _matches(gold: str, candidate: str) -> bool:
    from kotowake.evaluation.v2 import evaluate_jir_prediction

    try:
        return bool(evaluate_jir_prediction(gold, candidate).content_match)
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
