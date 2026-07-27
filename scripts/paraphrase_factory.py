"""Thin CLI: パラフレーズ生成（P4-090A 準拠）。

生成・判定・昇格のロジックは kotowake.v2.corpus.factory にある。
このスクリプトが持つのは HTTP caller と入出力だけである。

    python3 scripts/paraphrase_factory.py \
      --input examples/v2_dev_tune.jsonl \
      --splits data/corpus/splits.json \
      --output-dir data/corpus/run1 \
      --k 3

旧実装との違い:

```text
旧: 1応答 = 1レコード。応答内の複数行が束ねられ、judge は束を判定していた。
新: 生成器は構造化 JSON の候補リストを返す。候補ごとに1レコードを作り、
    候補ごとに独立して judge する。k は候補の個数を指す。
```

出力は corpus tier ごとに分けて書く。`train` に入るのは、
機械的検査・独立 judge・由来の完全性・重複/リーク検査をすべて通ったものだけ。
生成器と判定器が同一モデルなら、人手レビューを記録するまで `probe` に留まる。

このスクリプトは API キーが環境変数に無ければ何もしない。
課金される実行はユーザーの明示的な指示があるときだけ行うこと（AGENTS.md §19.1）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.factory import PERSONA_INSTRUCTIONS, generate_candidates
from kotowake.v2.corpus.migrate import write_records
from kotowake.v2.corpus.provenance import CorpusTier, ast_family_id

PERSONAS = sorted(PERSONA_INSTRUCTIONS)


def make_caller(
    *,
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int = 2000,
    timeout: float = 120.0,
):
    """OpenAI 互換エンドポイントを叩く caller を作る（stdlib のみ）。"""

    def call(messages: Sequence[dict[str, str]]) -> str:
        body: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return str(payload["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"request failed: {e}") from e

    return call


def load_split_map(path: str) -> dict[str, str]:
    source = Path(path)
    if not source.exists():
        return {}
    payload = json.loads(source.read_text(encoding="utf-8"))
    return dict(payload.get("assignment", {}).get("by_example", {}))


def main() -> int:
    ap = argparse.ArgumentParser(description="Paraphrase factory (one candidate per record)")
    ap.add_argument("--input", action="append", default=[], help="元例 JSONL（repeatable）")
    ap.add_argument("--splits", default="data/corpus/splits.json")
    ap.add_argument("--output-dir", default="data/corpus/run")
    ap.add_argument("--k", type=int, default=3, help="1例あたりの候補の個数")
    ap.add_argument("--sample", type=int, default=0, help="処理する元例の上限（0=全件）")
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--judge-model", default="", help="判定器（既定: --model と同じ）")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--judge-base-url", default="", help="判定器のエンドポイント")
    ap.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--judge-api-key-env", default="", help="判定器用のキー環境変数")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument(
        "--train-split",
        default="train",
        help="この split の元例だけを生成対象にする。dev_eval は生成に使わない。",
    )
    args = ap.parse_args()

    if not args.input:
        args.input = ["examples/v2_dev_tune.jsonl", "examples/v2_dev_pool_v2.jsonl"]

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        print(f"error: {args.api_key_env} is not set; no API call will be made.")
        return 1

    judge_model = args.judge_model or args.model
    judge_key = os.environ.get(args.judge_api_key_env or args.api_key_env, "")
    if judge_model == args.model:
        print("WARNING: generator と judge が同一モデル。")
        print("  出力は probe 止まりになり、人手レビューを記録するまで train へ上がらない。")

    split_map = load_split_map(args.splits)
    if not split_map:
        print(f"error: split assignment not found: {args.splits}")
        print("  先に scripts/corpus_split.py を実行して split を固定すること。")
        return 1

    generator = make_caller(
        base_url=args.base_url, model=args.model, api_key=api_key,
        temperature=args.temperature,
    )
    judge = make_caller(
        base_url=args.judge_base_url or args.base_url, model=judge_model,
        api_key=judge_key or api_key, temperature=0.1,
    )

    examples: list[dict[str, Any]] = []
    for path in args.input:
        source = Path(path)
        if not source.exists():
            print(f"skip (missing): {path}")
            continue
        for line in source.read_text(encoding="utf-8").splitlines():
            if line.strip():
                examples.append(json.loads(line))

    targets = [
        e for e in examples if split_map.get(str(e.get("id", ""))) == args.train_split
    ]
    print(f"{len(examples)} examples loaded; {len(targets)} in split '{args.train_split}'")
    if args.sample:
        targets = targets[: args.sample]
        print(f"limited to {len(targets)}")

    timestamp = datetime.now(timezone.utc).isoformat()
    records = []
    malformed = 0
    for position, example in enumerate(targets, 1):
        example_id = str(example.get("id", ""))
        persona = PERSONAS[position % len(PERSONAS)]
        print(f"  [{position}/{len(targets)}] {example_id} ({persona})")
        outcome = generate_candidates(
            source_example_id=example_id,
            original=str(example.get("input", "")),
            gold_jir=str(example.get("target_jir", "")),
            source_dataset=args.input[0],
            source_split=args.train_split,
            persona=persona,
            k=args.k,
            generator=generator,
            judge=judge,
            generator_model=args.model,
            judge_model=judge_model,
            generated_at=timestamp,
        )
        if outcome.generator_malformed:
            malformed += 1
            print(f"    malformed generator output: {outcome.generator_error}")
        records.extend(outcome.records)

    by_tier: Counter[str] = Counter(str(r.corpus_tier) for r in records)
    out_dir = Path(args.output_dir)
    for tier in CorpusTier:
        subset = [r for r in records if r.corpus_tier is tier]
        if subset:
            write_records(subset, out_dir / f"{tier}.jsonl")

    report = {
        "generated_at": timestamp,
        "generator_model": args.model,
        "judge_model": judge_model,
        "same_model": judge_model == args.model,
        "k": args.k,
        "inputs": len(targets),
        "candidates": len(records),
        "malformed_responses": malformed,
        "by_tier": dict(sorted(by_tier.items())),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )

    print()
    print(f"candidates          : {len(records)}")
    print(f"malformed responses : {malformed}")
    print(f"by tier             : {dict(sorted(by_tier.items()))}")
    print(f"output              : {out_dir}")
    print()
    print("受理率は意味的正しさを測らない。scripts/corpus_audit.py で tier と理由を確認すること。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
