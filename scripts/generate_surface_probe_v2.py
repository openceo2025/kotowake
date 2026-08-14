"""Generate the versioned P4-111J natural-surface probe.

The artifact is a diagnostic probe, not training data or a replacement for a
sealed evaluation set.  It is deliberately built from new equipment terms so
that the independent reviewer exercises the surface contract rather than the
P4-111H vocabulary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fact_jir(subject: str, obj: str, predicate: str, truth: str = "真") -> str:
    atom = f"{predicate}(主体={subject}, 対象={obj})"
    return f"事実 F1: {atom} = {truth}\n質問 Q1: {atom} = ?"


def _fact_cases(case_id: str, family: str, subject: str, obj: str, predicate: str) -> list[dict]:
    variants = (
        f"{subject}が{obj}を{predicate}した。{subject}は{obj}を{predicate}したか？",
        f"{obj}を{subject}が{predicate}した。{subject}は{obj}を{predicate}したか？",
        f"{obj}を{predicate}したのは{subject}である。{subject}は{obj}を{predicate}したか？",
        f"{obj}については{subject}が{predicate}した。{subject}は{obj}を{predicate}したか？",
    )
    expected = _fact_jir(subject, obj, predicate)
    return [
        {
            "case_id": f"{case_id}-{index}",
            "family_id": family,
            "variant": index,
            "input": text,
            "expected_jir": expected,
            "expected_logic_result": {
                "queries": [
                    {"query_id": "Q1", "atom": f"{predicate}(主体={subject}, 対象={obj})", "value": "真"}
                ]
            },
        }
        for index, text in enumerate(variants)
    ]


def _truth_cases(
    case_id: str,
    family: str,
    subject: str,
    obj: str,
    predicate: str,
    ending: str,
    truth: str,
) -> list[dict]:
    variants = (
        f"{subject}が{obj}を{predicate}{ending}。{subject}は{obj}を{predicate}したか？",
        f"{obj}を{subject}が{predicate}{ending}。{subject}は{obj}を{predicate}したか？",
    )
    atom = f"{predicate}(主体={subject}, 対象={obj})"
    expected = f"事実 F1: {atom} = {truth}\n質問 Q1: {atom} = ?"
    return [
        {
            "case_id": f"{case_id}-{index}",
            "family_id": family,
            "variant": index,
            "input": text,
            "expected_jir": expected,
            "expected_logic_result": {
                "queries": [{"query_id": "Q1", "atom": atom, "value": truth}]
            },
        }
        for index, text in enumerate(variants)
    ]


def _rule_cases(
    case_id: str,
    family: str,
    subject: str,
    condition_object: str,
    condition_predicate: str,
    consequence_object: str,
    consequence_predicate: str,
) -> list[dict]:
    condition = f"{condition_predicate}(主体={subject}, 対象={condition_object})"
    consequence = f"{consequence_predicate}(対象={consequence_object})"
    fact = condition
    variants = (
        f"{subject}が{condition_object}を{condition_predicate}した場合、{consequence_object}を{consequence_predicate}する。{subject}が{condition_object}を{condition_predicate}した。{consequence_object}を{consequence_predicate}するか？",
        f"{condition_object}を{subject}が{condition_predicate}した場合、{consequence_object}を{consequence_predicate}する。{condition_object}を{subject}が{condition_predicate}した。{consequence_object}を{consequence_predicate}するか？",
    )
    expected = (
        f"規則 R1: もし {condition} = 真 ならば {consequence} = 真\n"
        f"事実 F1: {fact} = 真\n"
        f"質問 Q1: {consequence} = ?"
    )
    return [
        {
            "case_id": f"{case_id}-{index}",
            "family_id": family,
            "variant": index,
            "input": text,
            "expected_jir": expected,
            "expected_logic_result": {
                "queries": [{"query_id": "Q1", "atom": consequence, "value": "真"}]
            },
        }
        for index, text in enumerate(variants)
    ]


def build_probe() -> dict:
    cases: list[dict] = []
    cases += _fact_cases("inspection-v2", "inspection-equivalence-v2", "巡回員", "非常灯", "点検")
    cases += _fact_cases("replacement-v2", "replacement-equivalence-v2", "保全員", "排気扇", "交換")
    cases += _fact_cases("fixation-v2", "fixation-equivalence-v2", "技術員", "配電盤", "固定")
    cases += _rule_cases("calibration-rule-v2", "calibration-rule-v2", "校正員", "流量計", "校正", "点検記録", "更新")
    cases += _rule_cases("control-rule-v2", "control-rule-v2", "保全員", "制御盤", "確認", "運転記録", "保存")
    cases += _truth_cases("negative-v2", "negative-v2", "警備員", "防火戸", "閉鎖", "しなかった", "偽")
    cases += _truth_cases("replacement-negative-v2", "replacement-negative-v2", "担当者", "漏電遮断器", "交換", "しなかった", "偽")
    cases += _truth_cases("uncertain-v2", "uncertain-v2", "作業員", "換気扇", "清掃", "したとは限らない", "不明")
    cases += _truth_cases("valve-uncertain-v2", "valve-uncertain-v2", "巡回員", "排水弁", "開放", "したとは限らない", "不明")
    return {
        "schema_version": "kotowake-surface-probe.v1",
        "review_status": "mechanical_contract_only",
        "review_method": "explicit_expected_jir_plus_independent_mechanical_checks",
        "purpose": "Versioned equipment-maintenance natural-surface compatibility probe; diagnostic only.",
        "source_contract": "p4-111j-new-vocabulary-v1",
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="docs/evaluation/surface-probe-v2.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing probe: {output}")
    payload = build_probe()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(payload['cases'])} cases to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
