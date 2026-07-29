"""別モデルが返した判定を thickened.jsonl に適用する。

    python3 scripts/apply_judge_response.py --response chatgpt.json --judge gpt-5

`scripts/export_judge_request.py` が出した依頼への返答を受ける。

## 返答をそのまま信じない

適用の前に検査する。

- 58 件すべてに判定があるか（取りこぼしは黙って通さない）
- 知らない candidate_id が混ざっていないか
- verdict が ACCEPT / REJECT のいずれかか
- REJECT に理由が書かれているか

一つでも欠ければ止める。judge の出力は関数の戻り値ではなく、
外から来たデータである。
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

JUDGE_PROMPT_VERSION = "thickened-review-v1"


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply an external judge's verdicts")
    ap.add_argument("--records", default="data/corpus/thickened.jsonl")
    ap.add_argument("--response", required=True, help="判定の JSON")
    ap.add_argument("--judge", required=True, help="判定したモデル名")
    ap.add_argument("--output", default="data/corpus/thickened_judged.jsonl")
    args = ap.parse_args()

    if args.judge.strip().lower().startswith("claude"):
        print(
            "判定者が Claude です。この 58 件は claude-opus-5 が生成したので、"
            "同じモデル系列では独立した判定になりません。",
            file=sys.stderr,
        )
        return 2

    verdicts = json.loads(Path(args.response).read_text(encoding="utf-8"))
    records = read_records(Path(args.records))
    known = {record.candidate_id for record in records}

    problems: list[str] = []
    missing = known - set(verdicts)
    if missing:
        problems.append(f"判定の無いレコードが {len(missing)} 件: {sorted(missing)[:5]}")
    unknown = set(verdicts) - known
    if unknown:
        problems.append(f"知らない candidate_id が {len(unknown)} 件: {sorted(unknown)[:5]}")
    for candidate_id, entry in verdicts.items():
        if not isinstance(entry, dict):
            problems.append(f"{candidate_id}: 辞書ではない")
            continue
        verdict = entry.get("verdict")
        if verdict not in ("ACCEPT", "REJECT"):
            problems.append(f"{candidate_id}: verdict が {verdict!r}")
        if verdict == "REJECT" and not str(entry.get("reason", "")).strip():
            problems.append(f"{candidate_id}: REJECT なのに理由が無い")

    if problems:
        print("返答をそのまま適用できません:", file=sys.stderr)
        for problem in problems[:20]:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    tiers: Counter[str] = Counter()
    out_records = []
    for record in records:
        entry = verdicts[record.candidate_id]
        verdict = str(entry["verdict"])
        checks = run_mechanical_checks(
            record.original, record.paraphrase, record.gold_jir
        )
        updated = replace(
            record,
            mechanical_checks=checks,
            judge_model=args.judge,
            judge_prompt_version=JUDGE_PROMPT_VERSION,
            judge_verdict=verdict,
            judge_confidence=float(entry.get("confidence", 0.0)),
            judge_reason=str(entry.get("reason", "")),
            review_status=(
                ReviewStatus.APPROVED if verdict == "ACCEPT" else ReviewStatus.REJECTED
            ),
            review_method=(
                f"independent model review ({args.judge}); "
                f"generator was {record.generator_model}"
            ),
            review_notes=str(entry.get("reason", "")),
        )
        decision = decide_tier(updated)
        updated = replace(updated, corpus_tier=decision.tier)
        tiers[decision.tier.value] += 1
        out_records.append(updated)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in out_records:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    counts = Counter(v["verdict"] for v in verdicts.values())
    print(f"判定: {dict(counts)}")
    print(f"tier: {dict(tiers)}")
    print(f"{out} に書き出しました")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
