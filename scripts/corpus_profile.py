"""Thin CLI: コーパスの分布プロファイルと退化の検査（roadmap-v3 G3 / B）。

    python3 scripts/corpus_profile.py --output docs/reports/v2-g3-corpus-profile.md

G3 の失敗（dev で伸びた改善が凍結で転移しない）を検出できるようにするための計測。
凍結セットは行数と metadata の集計にのみ使い、gold JIR の内容は
述語名の抽出以外に用いない（規則・辞書・プロンプトへ流用しない）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.profile import (
    capability_distance,
    compare,
    profile_rows,
    render_report,
)


def load(path: str) -> list[dict]:
    source = Path(path)
    if not source.exists():
        return []
    return [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Corpus distribution profile")
    ap.add_argument("--output", default="docs/reports/v2-g3-corpus-profile.md")
    ap.add_argument("--json-output", default="docs/reports/v2-g3-corpus-profile.json")
    args = ap.parse_args()

    sources = {
        "dev_tune": ["examples/v2_dev_tune.jsonl"],
        "dev_pool_v2": ["examples/v2_dev_pool_v2.jsonl"],
        "dev_eval": ["examples/v2_dev_eval.jsonl"],
        "golden (all non-frozen)": [
            "examples/v2_golden.jsonl",
            "examples/v2_golden_expanded.jsonl",
            "examples/v2_golden_l4_l5.jsonl",
            "examples/v2_golden_l6.jsonl",
            "examples/v2_golden_phase3_200.jsonl",
        ],
        "frozen (read only)": ["examples/v2_eval_phaseA.jsonl"],
    }

    profiles = []
    rows_by_name = {}
    for name, paths in sources.items():
        rows = []
        for path in paths:
            rows += load(path)
        if not rows:
            continue
        rows_by_name[name] = rows
        profiles.append(profile_rows(name, rows))

    tune_rows = rows_by_name.get("dev_tune", []) + rows_by_name.get("dev_pool_v2", [])
    comparisons = []
    if tune_rows:
        tune_profile = profile_rows("dev_tune + dev_pool_v2", tune_rows)
        for held_out in ("dev_eval", "frozen (read only)"):
            if held_out in rows_by_name:
                comparisons.append(
                    compare(tune_profile, profile_rows(held_out, rows_by_name[held_out]))
                )

    report = render_report(profiles, comparisons)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n", encoding="utf-8")

    payload = {
        "profiles": [p.to_jsonable() for p in profiles],
        "comparisons": [c.to_jsonable() for c in comparisons],
        "capability_distance": {
            p.name: capability_distance(p) for p in profiles
        },
    }
    Path(args.json_output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    for profile in profiles:
        print(
            f"{profile.name:26} rows={profile.rows:5} preds={len(profile.predicates):4} "
            f"/row={profile.predicates_per_row:.2f} L0={profile.capability_shares.get('L0',0):.0%} "
            f"dist={capability_distance(profile):.3f}"
        )
    print()
    for comparison in comparisons:
        print(
            f"{comparison.left.name} -> {comparison.right.name}: "
            f"held-out の {comparison.right_covered_by_left:.1%} が学習側にも存在"
        )
    print()
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
