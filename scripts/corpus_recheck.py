"""隔離プールに機械チェックを走らせ直し、結果を記録したレコードを書き出す。

    python3 scripts/corpus_recheck.py \
      --records data/corpus/quarantine.jsonl \
      --output data/corpus/quarantine_checked.jsonl

隔離プールのレコードは `mechanical_checks` が未実施の既定値のまま保存されて
いた（`single_line=False, non_empty=False, differs_from_original=False`）。
`decide_tier` はこれを「合格」と誤読しないよう防壁を持っているので、
tier の判定自体は正しく quarantine のままだったが、**なぜ落ちているのかが
「審査待ち」に隠れて見えなかった**。

機械チェックは LLM を使わない純粋なコードであり、課金も判断も要らない。
走らせれば、審査が要るものと、審査以前に機械で落ちるものが分離できる。

入力は書き換えない。新しいファイルへ書き出す。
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-run mechanical checks over a pool")
    ap.add_argument("--records", default="data/corpus/quarantine.jsonl")
    ap.add_argument("--output", default="data/corpus/quarantine_checked.jsonl")
    ap.add_argument(
        "--report", default="", help="内訳を書き出す先（省略時は標準出力のみ）"
    )
    args = ap.parse_args()

    records = read_records(Path(args.records))
    failures: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    blocked: Counter[str] = Counter()

    rechecked = []
    for record in records:
        checks = run_mechanical_checks(
            record.original, record.paraphrase, record.gold_jir
        )
        updated = replace(record, mechanical_checks=checks)
        rechecked.append(updated)

        if not checks.ok:
            for failure in checks.failures:
                failures[failure.split(":")[0]] += 1
        decision = decide_tier(updated)
        tiers[decision.tier.value] += 1
        for reason in decision.reasons:
            blocked[reason.split(":")[0]] += 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in rechecked:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    lines = [
        f"レコード      : {len(records)}",
        f"書き出し先    : {out}",
        "",
        "機械チェックに落ちた件数（種別ごと）:",
    ]
    lines += [f"  {v:>5}  {k}" for k, v in failures.most_common()]
    lines += ["", "再判定後の tier:"]
    lines += [f"  {v:>5}  {k}" for k, v in tiers.most_common()]
    lines += ["", "残る阻害要因:"]
    lines += [f"  {v:>5}  {k}" for k, v in blocked.most_common()]
    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
