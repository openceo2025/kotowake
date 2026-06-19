"""Coverage taxonomy for Japanese logical expressions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .dataset import V2Example, load_jsonl


@dataclass(frozen=True)
class CoverageEntry:
    entry_id: str
    capability: str
    category: str
    japanese_markers: tuple[str, ...]
    jir_constructs: tuple[str, ...]
    operator_aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.entry_id,
            "capability": self.capability,
            "category": self.category,
            "japanese_markers": list(self.japanese_markers),
            "jir_constructs": list(self.jir_constructs),
            "operator_aliases": list(self.operator_aliases),
        }


TAXONOMY: tuple[CoverageEntry, ...] = (
    CoverageEntry(
        "l0.fact",
        "L0",
        "事実",
        ("である", "した", "する"),
        ("事実", "真"),
        ("FACT",),
    ),
    CoverageEntry(
        "l0.negation",
        "L0",
        "否定",
        ("ない", "わけではない", "とはいえない"),
        ("真理値=偽",),
        ("NOT",),
    ),
    CoverageEntry(
        "l0.unknown",
        "L0",
        "不明",
        ("とは限らない", "断言できない", "かもしれない"),
        ("真理値=不明", "推定真", "推定偽"),
        ("UNKNOWN", "PRESUMED_TRUE", "PRESUMED_FALSE"),
    ),
    CoverageEntry(
        "l1.if_then",
        "L1",
        "条件",
        ("ならば", "場合", "とき", "なら"),
        ("規則", "もし", "ならば"),
        ("IF_THEN",),
    ),
    CoverageEntry(
        "l1.missing_premise",
        "L1",
        "不足前提",
        ("か", "判定できるか"),
        ("質問", "不足前提"),
        ("MISSING_PREMISE",),
    ),
    CoverageEntry(
        "l2.exception",
        "L2",
        "例外",
        ("ただし", "例外として", "場合は"),
        ("例外", "優先"),
        ("EXCEPT",),
    ),
    CoverageEntry(
        "l2.priority",
        "L2",
        "優先",
        ("より強い", "優先する"),
        ("優先",),
        ("PRIORITY",),
    ),
    CoverageEntry(
        "l3.variable",
        "L3",
        "変数規則",
        ("なら", "すべて", "任意の"),
        ("?X", "規則"),
        ("FOR_ALL", "VARIABLE_RULE"),
    ),
    CoverageEntry(
        "l4.quantifier",
        "L4",
        "量化",
        ("全員", "誰か", "誰も", "一部"),
        ("量化", "存在", "全称"),
        ("EXISTS", "FORALL", "QUANTIFIER"),
    ),
    CoverageEntry(
        "l4.focus",
        "L4",
        "焦点・限定",
        ("だけ", "のみ", "しか"),
        ("限定", "only"),
        ("ONLY", "FOCUS"),
    ),
    CoverageEntry(
        "l5.closed_world",
        "L5",
        "閉世界・未証明",
        ("証明できない", "登録されていない", "以外"),
        ("閉世界", "未証明"),
        ("CLOSED_WORLD", "NAF"),
    ),
    CoverageEntry(
        "l6.numeric_constraint",
        "L6",
        "数値制約",
        ("以上", "以下", "未満", "超過"),
        ("以上", "以下", "未満", "超過"),
        ("NUMERIC_CONSTRAINT",),
    ),
    CoverageEntry(
        "l6.date_constraint",
        "L6",
        "日付・期間制約",
        ("以前", "以後", "日以内", "期間"),
        ("以前", "以後", "日数以内", "期間以内"),
        ("DATE_CONSTRAINT", "DURATION_CONSTRAINT"),
    ),
    CoverageEntry(
        "l6.set_constraint",
        "L6",
        "集合・個数制約",
        ("含む", "少なくとも", "高々", "ちょうど"),
        ("含む", "部分集合", "少なくとも", "高々", "ちょうど"),
        ("SET_CONSTRAINT", "CARDINALITY_CONSTRAINT"),
    ),
)


@dataclass(frozen=True)
class CoverageReport:
    total_examples: int
    covered: dict[str, int]
    by_capability: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        uncovered = [entry.entry_id for entry in TAXONOMY if self.covered.get(entry.entry_id, 0) == 0]
        return {
            "total_examples": self.total_examples,
            "covered": dict(sorted(self.covered.items())),
            "by_capability": dict(sorted(self.by_capability.items())),
            "uncovered": uncovered,
            "taxonomy": [entry.to_dict() for entry in TAXONOMY],
        }


def build_coverage_report(examples: list[V2Example]) -> CoverageReport:
    covered: Counter[str] = Counter()
    by_capability: Counter[str] = Counter()
    for example in examples:
        capability = str(example.metadata.get("capability", "UNLABELED"))
        operator = str(example.metadata.get("operator", ""))
        by_capability[capability] += 1
        for entry in TAXONOMY:
            if _matches(entry, example, capability, operator):
                covered[entry.entry_id] += 1
    return CoverageReport(len(examples), dict(covered), dict(by_capability))


def _matches(
    entry: CoverageEntry,
    example: V2Example,
    capability: str,
    operator: str,
) -> bool:
    if capability != entry.capability:
        return False
    if operator and operator in entry.operator_aliases:
        return True
    text = f"{example.input}\n{example.target_jir}"
    return any(marker in text for marker in entry.japanese_markers + entry.jir_constructs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report JIR coverage taxonomy")
    parser.add_argument("--data", action="append", required=True, help="v2 JSONL data path")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)

    examples: list[V2Example] = []
    for path in args.data:
        examples.extend(load_jsonl(Path(path)))
    report = build_coverage_report(examples)

    if args.format == "json":
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    payload = report.to_dict()
    print("JIR Coverage Report")
    print(f"total_examples: {payload['total_examples']}")
    print("by_capability:")
    for capability, count in payload["by_capability"].items():
        print(f"  {capability}: {count}")
    print("uncovered:")
    for entry_id in payload["uncovered"]:
        print(f"  {entry_id}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
