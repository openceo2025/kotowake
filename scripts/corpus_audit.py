"""Thin CLI: コーパス監査レポートを生成する（P4-090D / 完了条件10）。

    python3 scripts/corpus_audit.py \
      --records data/corpus/quarantine.jsonl \
      --splits data/corpus/splits.json \
      --output docs/reports/corpus-audit.md

受理率は意味的正しさの指標ではない。この報告は tier とその理由を出す。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.audit import build_audit_report
from kotowake.v2.corpus.migrate import read_records


def main() -> int:
    ap = argparse.ArgumentParser(description="Corpus integrity audit report")
    ap.add_argument("--records", action="append", default=[], help="候補レコード JSONL（repeatable）")
    ap.add_argument("--splits", default="data/corpus/splits.json", help="corpus_split.py の出力")
    ap.add_argument("--output", default="docs/reports/corpus-audit.md")
    ap.add_argument("--json-output", default="data/corpus/audit.json")
    args = ap.parse_args()

    if not args.records:
        args.records = ["data/corpus/quarantine.jsonl"]

    records = []
    for path in args.records:
        source = Path(path)
        if not source.exists():
            print(f"skip (missing): {path}")
            continue
        loaded = read_records(source)
        print(f"{path}: {len(loaded)} records")
        records.extend(loaded)

    overlap = None
    splits_path = Path(args.splits)
    if splits_path.exists():
        overlap = json.loads(splits_path.read_text(encoding="utf-8")).get("overlap")

    report = build_audit_report(records, family_overlap=overlap)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.render() + "\n", encoding="utf-8")

    json_out = Path(args.json_output)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(report.to_jsonable(), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print()
    print(f"total          : {report.total}")
    print(f"by tier        : {dict(sorted(report.by_tier.items()))}")
    print(f"multiline      : {report.multiline_violations}")
    print(f"duplicates     : {report.duplicates}")
    print(f"same-model     : {report.same_model_generator_judge}")
    print(f"markdown report: {args.output}")
    print(f"json report    : {args.json_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
