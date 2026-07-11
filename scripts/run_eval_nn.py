"""既存 NN parser を Phase A 凍結セットで測る（Phase B の未完宿題）。

規則ブリッジ（run_phaseA_baseline.py）・LLM（phaseC_llm_convert.py）と
**同一のスコアラ** `evaluate_jir_prediction` を使い、apples-to-apples に比較する。

CPU のビームサーチは低速なので既定で --sample を使う。GPU なら --sample 0 で全件。

Usage (WSL):
  cd /mnt/c/dev/kotowake && source .venv/bin/activate
  python3 scripts/run_eval_nn.py \
    --checkpoint checkpoints/best_model.pt \
    --tokenizer  checkpoints/kotowake_tokenizer.model \
    --sample 30
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.v2.dataset import load_jsonl


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure existing NN parser on Phase A eval set")
    ap.add_argument("--data", default="examples/v2_eval_phaseA.jsonl")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    ap.add_argument("--tokenizer", default="checkpoints/kotowake_tokenizer.model")
    ap.add_argument("--sample", type=int, default=30, help="0 = all (slow on CPU)")
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--beam-size", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output", default="docs/reports/phaseA-nn.json")
    args = ap.parse_args()

    # torch/model は WSL 依存なので遅延 import
    from kotowake.models.infer import load_model, generate, GenerationConfig

    examples = load_jsonl(args.data)
    if args.sample and args.sample < len(examples):
        import random
        examples = random.Random(args.sample_seed).sample(examples, args.sample)
    print(f"Scoring {len(examples)} examples with NN {args.checkpoint}")

    model, tok = load_model(args.checkpoint, args.tokenizer, device=args.device)
    gen_cfg = GenerationConfig(beam_size=args.beam_size)

    by_level: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "match": 0})
    details: list[dict[str, Any]] = []
    match = 0
    for i, ex in enumerate(examples, 1):
        try:
            pred = generate(model, tok, ex.input, config=gen_cfg)
        except Exception as e:
            pred = f"# nn_error: {e}"
        scores = evaluate_jir_prediction(ex.target_jir, pred) if pred else None
        cm = bool(scores.content_match) if scores else False
        cap = str(ex.metadata.get("capability", "?"))
        by_level[cap]["total"] += 1
        if cm:
            by_level[cap]["match"] += 1
            match += 1
        details.append({"id": ex.example_id, "input": ex.input,
                        "predicted_jir": pred, "content_match": cm})
        if i % 10 == 0:
            print(f"  {i}/{len(examples)} ...")

    total = len(examples)
    report = {
        "total": total,
        "content_match": match,
        "content_match_rate": match / max(total, 1),
        "checkpoint": args.checkpoint,
        "sample": args.sample or None,
        "by_level": {
            cap: {"total": d["total"], "match": d["match"],
                  "rate": d["match"] / max(d["total"], 1)}
            for cap, d in sorted(by_level.items())
        },
        "details": details,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(f"\nNN content_match: {match}/{total} ({report['content_match_rate']:.1%})")
    for cap, d in report["by_level"].items():
        print(f"  {cap}: {d['match']}/{d['total']} ({d['rate']:.1%})")
    print(f"report → {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
