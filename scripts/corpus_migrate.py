"""Thin CLI: legacy パラフレーズバンドルを quarantine レコードへ移行する。

実装は kotowake.v2.corpus.migrate にある。このスクリプトは入出力だけを担う。

    python3 scripts/corpus_migrate.py \
      --legacy data/paraphrase_factory/accepted.jsonl \
      --legacy data/paraphrase_factory/rejected.jsonl \
      --output data/corpus/quarantine.jsonl

既存の legacy ファイルは読むだけで、書き換えも削除もしない（AGENTS.md §19.5）。
出力は必ず quarantine であり、accepted へ昇格する経路はこの CLI に無い。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.migrate import migrate_legacy_file, write_records
from kotowake.v2.corpus.provenance import CorpusTier


def build_id_lookup(paths: list[str]) -> dict[str, str]:
    """元例データセットから 原文 -> 例ID の対応表を作る。"""
    id_by_input: dict[str, str] = {}
    for path in paths:
        source = Path(path)
        if not source.exists():
            continue
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("input", ""))
            if text:
                id_by_input.setdefault(text, str(row.get("id", "")))
    return id_by_input


def load_split_map(path: str) -> dict[str, str]:
    """corpus_split.py が固定した 例ID -> split の割り当てを読む。"""
    source = Path(path)
    if not source.exists():
        return {}
    payload = json.loads(source.read_text(encoding="utf-8"))
    return dict(payload.get("assignment", {}).get("by_example", {}))


def legacy_generated_at(paths: list[str]) -> str:
    """legacy の report.json から生成時刻を拾う。無ければ空。"""
    for path in paths:
        report = Path(path).parent / "report.json"
        if report.exists():
            try:
                return str(json.loads(report.read_text(encoding="utf-8")).get("generated_at", ""))
            except Exception:
                continue
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Migrate legacy paraphrase bundles to quarantine")
    ap.add_argument("--legacy", action="append", default=[], help="legacy JSONL (repeatable)")
    ap.add_argument(
        "--source",
        action="append",
        default=[
            "examples/v2_dev_tune.jsonl",
            "examples/v2_dev_pool_v2.jsonl",
            "examples/v2_dev_eval.jsonl",
        ],
        help="元例データセット（原文→IDの対応に使う）",
    )
    ap.add_argument("--output", default="data/corpus/quarantine.jsonl")
    ap.add_argument("--splits", default="data/corpus/splits.json")
    ap.add_argument("--generator-model", default="deepseek-v4-pro")
    ap.add_argument("--judge-model", default="deepseek-v4-pro")
    ap.add_argument("--generated-at", default="", help="legacy 生成時刻（既定: report.json から）")
    args = ap.parse_args()

    if not args.legacy:
        args.legacy = [
            "data/paraphrase_factory/accepted.jsonl",
            "data/paraphrase_factory/rejected.jsonl",
        ]

    id_lookup = build_id_lookup(args.source)
    split_map = load_split_map(args.splits)
    generated_at = args.generated_at or legacy_generated_at(args.legacy)
    if not split_map:
        print(f"warning: split assignment not found ({args.splits}); source_split will be empty")

    records = []
    for path in args.legacy:
        source = Path(path)
        if not source.exists():
            print(f"skip (missing): {path}")
            continue
        migrated = migrate_legacy_file(
            source,
            generator_model=args.generator_model,
            judge_model=args.judge_model,
            generated_at=generated_at,
            id_lookup=id_lookup,
        )
        print(f"{path}: {len(migrated)} quarantine records")
        records.extend(migrated)

    # split は corpus_split.py が固定したものを引く。ここで新たに決めない。
    records = [replace(r, source_split=split_map.get(r.source_example_id, "")) for r in records]

    written = write_records(records, args.output)

    assert all(r.corpus_tier is CorpusTier.QUARANTINE for r in records)
    linked = sum(1 for r in records if not r.source_example_id.startswith("legacy-"))
    with_split = sum(1 for r in records if r.source_split)

    print()
    print(f"total quarantine records  : {written}")
    print(f"linked to a source example: {linked}/{written}")
    print(f"with a fixed split        : {with_split}/{written}")
    print(f"generated_at              : {generated_at or '(unknown)'}")
    print(f"output                    : {args.output}")
    print()
    print("すべて quarantine。再判定または人手レビューを経ずに train へは上がらない。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
