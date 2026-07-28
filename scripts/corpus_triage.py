"""機械チェックの不合格を先に却下し、審査が要る件数を確定する。

    python3 scripts/corpus_triage.py \
      --records data/corpus/quarantine.jsonl \
      --output data/corpus/triaged.jsonl

機械チェックに落ちたレコードは、審査に回す必要がない。原文にあった否定・
様相・数量が失われているのに gold をそのまま引き継いでいるので、
意味の判断を待つまでもなく学習に使えない。

これは「人手レビューの代行」ではない。`review_method` に機械検査である
ことを記録した上で REJECTED にする。docs/eval-set-phaseA-spec.md §4-6 が
認める検証者のうち「コードの表に根拠を持つ機械的検査」に当たる。

合格したレコードの `review_status` は触らない。そこは本当に審査が要る。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.gates import decide_tier, run_mechanical_checks
from kotowake.v2.corpus.migrate import read_records
from kotowake.v2.corpus.provenance import ReviewStatus

REVIEW_METHOD = "mechanical_checks(gates.run_mechanical_checks)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Reject mechanical failures up front")
    ap.add_argument("--records", default="data/corpus/quarantine.jsonl")
    ap.add_argument("--output", default="data/corpus/triaged.jsonl")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    records = read_records(Path(args.records))

    rejected = 0
    reject_reasons: Counter[str] = Counter()
    # 審査が要るものを、split と persona で数える
    pending_by_split: Counter[str] = Counter()
    pending_by_persona: Counter[str] = Counter()
    rejected_by_split: Counter[str] = Counter()
    tiers: Counter[str] = Counter()

    triaged = []
    for record in records:
        checks = run_mechanical_checks(
            record.original, record.paraphrase, record.gold_jir
        )
        updated = replace(record, mechanical_checks=checks)

        if not checks.ok:
            updated = replace(
                updated,
                review_status=ReviewStatus.REJECTED,
                review_method=REVIEW_METHOD,
                review_notes="; ".join(checks.failures),
            )
            rejected += 1
            rejected_by_split[record.source_split] += 1
            for failure in checks.failures:
                reject_reasons[failure.split(":")[0]] += 1
        else:
            pending_by_split[record.source_split] += 1
            pending_by_persona[record.persona] += 1

        triaged.append(updated)
        tiers[decide_tier(updated).tier.value] += 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in triaged:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    remaining = len(records) - rejected
    train_split = pending_by_split.get("train", 0)
    lines = [
        f"レコード              : {len(records)}",
        f"機械チェックで却下    : {rejected}",
        f"審査が残る            : {remaining}",
        f"  うち train split    : {train_split}  ← train 昇格の候補",
        f"  うち held-out split : {remaining - train_split}  ← 元から train 候補外",
        "",
        "却下の内訳:",
    ]
    lines += [f"  {v:>5}  {k}" for k, v in reject_reasons.most_common()]
    lines += ["", "却下を split 別に:"]
    lines += [f"  {v:>5}  {k}" for k, v in rejected_by_split.most_common()]
    lines += ["", "審査が残るものを persona 別に:"]
    lines += [f"  {v:>5}  {k}" for k, v in pending_by_persona.most_common()]
    lines += ["", "triage 後の tier:"]
    lines += [f"  {v:>5}  {k}" for k, v in tiers.most_common()]
    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
