"""tier ごとに学習・評価用のデータセットを書き出す。

    python3 scripts/corpus_export.py \
      --records data/corpus/judged_tierfix_v4.jsonl \
      --train-output examples/v2_corpus_train_tierfix_v4.jsonl \
      --dev-output examples/v2_corpus_dev_tierfix_v4.jsonl

`V2Example.from_jir` が AST・論理実行結果・Trace・回答を決定論的に埋める
ので、ここが持つのは input / target_jir / 由来のメタデータだけである。

入力は**言い換え**の側にする。原文は既存のデータセットに入っており、
このコーパスの価値は言い換えが持つ残差にある。

規則層の出力も併せて記録する。NN に全体を生成させるのではなく、
規則層の出力との差分（delta）を直させるための素材である
（docs/nn-input-layer-design.md §4.1）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.corpus.migrate import read_records
from kotowake.v2.corpus.provenance import CorpusTier
from kotowake.v2.dataset import V2Example

def main() -> int:
    ap = argparse.ArgumentParser(description="Export corpus tiers as datasets")
    ap.add_argument("--records", default="data/corpus/judged_tierfix_v4.jsonl")
    ap.add_argument(
        "--train-output", default="examples/v2_corpus_train_tierfix_v4.jsonl"
    )
    ap.add_argument(
        "--dev-output", default="examples/v2_corpus_dev_tierfix_v4.jsonl"
    )
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    source = Path(args.records)
    if not source.is_file():
        ap.error(f"records file does not exist: {source}")
    exports = {
        CorpusTier.TRAIN: Path(args.train_output),
        CorpusTier.DEV_EVAL: Path(args.dev_output),
    }
    targets = list(exports.values()) + ([Path(args.report)] if args.report else [])
    if len({path.resolve() for path in targets}) != len(targets):
        ap.error("output and report paths must be distinct")
    for path in targets:
        if path.resolve() == source.resolve():
            ap.error(f"refusing to overwrite input: {path}")
        if path.exists():
            ap.error(f"refusing to overwrite existing artifact: {path}")

    records = read_records(source)
    lines_out: list[str] = []

    for tier, out in exports.items():
        subset = [r for r in records if r.corpus_tier is tier]
        written = 0
        skipped: Counter[str] = Counter()
        with_delta = 0

        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for record in subset:
                try:
                    rule_jir = natural_to_jir(record.paraphrase)
                except Exception:
                    rule_jir = ""
                delta = True
                if rule_jir:
                    try:
                        delta = not evaluate_jir_prediction(
                            record.gold_jir, rule_jir
                        ).content_match
                    except Exception:
                        delta = True
                with_delta += bool(delta)

                try:
                    example = V2Example.from_jir(
                        example_id=record.candidate_id,
                        input=record.paraphrase,
                        target_jir=record.gold_jir,
                        metadata={
                            "corpus_tier": str(tier),
                            "source_split": record.source_split,
                            "persona": record.persona,
                            "ast_family_id": record.ast_family_id,
                            "root_example_id": record.root_example_id,
                            "generator_model": record.generator_model,
                            "judge_model": record.judge_model,
                            "review_method": record.review_method,
                            # 規則層の出力と、それが gold と食い違うか。
                            # NN が直すべき残差はここにある。
                            "rule_jir": rule_jir,
                            "has_delta": delta,
                        },
                    )
                except Exception as exc:
                    skipped[type(exc).__name__] += 1
                    continue
                handle.write(
                    json.dumps(example.to_jsonable(), ensure_ascii=False) + "\n"
                )
                written += 1

        families = len({r.ast_family_id for r in subset})
        lines_out += [
            f"{out}",
            f"  レコード   : {written}/{len(subset)}",
            f"  AST 族     : {families}",
            f"  delta あり : {with_delta} ({with_delta / max(len(subset), 1):.1%})",
        ]
        if skipped:
            lines_out.append(f"  除外       : {dict(skipped)}")
        lines_out.append("")

    text = "\n".join(lines_out)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
