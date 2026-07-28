"""族単位の judge 結果をレコードへ適用する。

    python3 scripts/corpus_judge.py \
      --records data/corpus/quarantine.jsonl \
      --verdicts data/corpus/verdicts.json \
      --output data/corpus/judged.jsonl

## なぜ族単位か

機械チェックを通った 3011 件は AST 族が 177 しかない。族の中で gold は
一つで、違うのは表層の言い換えだけである。したがって判定の単位は族である。

## 判定の根拠を偽らないこと

`judge_reason` に、その族で**実際に何件読んだか**を記録する。全件読んで
いないなら「標本を読んだ」と書く。読んでいないものを読んだことにしない。

機械チェックが落とすもの（否定の反転・様相の変化・数量や固有名の欠落・
gold 引数の消失・発話行為の欠落）は判定以前に除かれているので、
ここで見るのは**それらを通り抜けた意味のずれ**だけである。

## judge は生成器と別モデルでなければならない

`gates.decide_tier` は generator == judge のとき人手レビューの記録を要求する。
このプールの生成器は deepseek-v4-pro なので、別モデルが judge を務めれば
その要求は立たない。逆に、自分が生成したデータを自分で judge することは
できない。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.gates import decide_tier, run_mechanical_checks
from kotowake.v2.corpus.migrate import read_records
from kotowake.v2.corpus.provenance import ReviewStatus, ast_family_id

JUDGE_MODEL = "claude-opus-5"
JUDGE_PROMPT_VERSION = "family-review-v1"
REVIEW_METHOD = "family-level review by an independent model (generator: deepseek-v4-pro)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply family-level verdicts")
    ap.add_argument("--records", default="data/corpus/quarantine.jsonl")
    ap.add_argument("--verdicts", default="data/corpus/verdicts.json")
    ap.add_argument("--output", default="data/corpus/judged.jsonl")
    ap.add_argument("--report", default="")
    ap.add_argument(
        "--frozen",
        default="examples/v2_eval_phaseA.jsonl",
        help="凍結評価セット。ここと族を共有するものは train へ上げない",
    )
    args = ap.parse_args()

    verdicts: dict[str, dict] = json.loads(
        Path(args.verdicts).read_text(encoding="utf-8")
    )
    records = read_records(Path(args.records))

    # 学習に使ってはならない族を先に集める。
    # held-out split のレコードと凍結評価セットの両方から取る。
    # これを decide_tier に渡さないとリーク検査が働かない。
    held_out_families = {
        record.ast_family_id
        for record in records
        if record.source_split in ("dev_eval", "eval_frozen", "frozen_eval")
    }
    frozen_path = Path(args.frozen)
    if frozen_path.exists():
        for line in frozen_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                held_out_families.add(
                    ast_family_id(str(json.loads(line)["target_jir"]))
                )
    held_out_families.discard("")
    print(f"学習に使えない族: {len(held_out_families)}")

    seen_candidates: set[str] = set()

    tiers: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    applied = 0
    judged_families: set[str] = set()

    out_records = []
    for record in records:
        checks = run_mechanical_checks(
            record.original, record.paraphrase, record.gold_jir
        )
        updated = replace(record, mechanical_checks=checks)

        if not checks.ok:
            updated = replace(
                updated,
                review_status=ReviewStatus.REJECTED,
                review_method="mechanical_checks(gates.run_mechanical_checks)",
                review_notes="; ".join(checks.failures),
            )
        else:
            entry = verdicts.get(record.ast_family_id)
            if entry is not None:
                verdict = str(entry.get("verdict", ""))
                sampled = int(entry.get("sampled", 0))
                total = int(entry.get("total", 0))
                note = str(entry.get("note", ""))
                updated = replace(
                    updated,
                    judge_model=JUDGE_MODEL,
                    judge_prompt_version=JUDGE_PROMPT_VERSION,
                    judge_verdict=verdict,
                    judge_confidence=float(entry.get("confidence", 0.0)),
                    judge_reason=(
                        f"family review: sampled {sampled}/{total}. {note}".strip()
                    ),
                    review_status=(
                        ReviewStatus.APPROVED
                        if verdict == "ACCEPT"
                        else ReviewStatus.REJECTED
                    ),
                    review_method=REVIEW_METHOD,
                    review_notes=note,
                )
                applied += 1
                judged_families.add(record.ast_family_id)

        duplicate = updated.candidate_id in seen_candidates
        seen_candidates.add(updated.candidate_id)
        leaked = (
            updated.source_split not in ("dev_eval", "eval_frozen", "frozen_eval")
            and updated.ast_family_id in held_out_families
        )
        decision = decide_tier(updated, duplicate=duplicate, leaked=leaked)
        updated = replace(updated, corpus_tier=decision.tier)
        tiers[decision.tier.value] += 1
        for reason in decision.reasons:
            reasons[reason.split(":")[0]] += 1
        out_records.append(updated)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in out_records:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    by_tier_split: dict[str, Counter[str]] = defaultdict(Counter)
    for record in out_records:
        by_tier_split[record.corpus_tier.value][record.source_split] += 1

    lines = [
        f"判定を適用した族: {len(judged_families)}",
        f"判定を適用したレコード: {applied}",
        f"生成時刻: {datetime.now(timezone.utc).isoformat()}",
        "",
        "tier:",
    ]
    lines += [f"  {v:>5}  {k}" for k, v in tiers.most_common()]
    lines += ["", "tier x split:"]
    for tier in sorted(by_tier_split):
        for split, n in by_tier_split[tier].most_common():
            lines.append(f"  {n:>5}  {tier} / {split}")
    lines += ["", "理由:"]
    lines += [f"  {v:>5}  {k}" for k, v in reasons.most_common()]
    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
