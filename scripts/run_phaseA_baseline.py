"""Phase A baseline measurement — rule-only natural→JIR content_match.

Runs the deterministic rule bridge (kotowake.nlp.converter) against the Phase A
frozen eval set and reports content_match by level, operator, and residual_type.

Usage (WSL):
  cd /mnt/c/dev/kotowake && source .venv/bin/activate
  python3 scripts/run_phaseA_baseline.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kotowake.evaluation.v2 import (
    AstSlotScores,
    EvaluationSummary,
    evaluate_jir_prediction,
)
from kotowake.nlp.converter import natural_to_jir_result
from kotowake.v2.dataset import V2Example, load_jsonl


def run_rule_only_baseline(examples: list[V2Example]) -> dict[str, Any]:
    """Run rule-bridge natural→JIR and evaluate against gold."""

    results: list[dict[str, Any]] = []
    by_level: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "match": 0})
    by_operator: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "match": 0})
    by_residual: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "match": 0})
    by_level_residual: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"total": 0, "match": 0})
    )

    for example in examples:
        meta = example.metadata
        cap = str(meta.get("capability", "?"))
        op = str(meta.get("operator", "?"))
        rtype = str(meta.get("residual_type", "?"))
        hardness = str(meta.get("hardness", "?"))

        # Run rule bridge
        try:
            result = natural_to_jir_result(example.input)
            predicted_jir = result.jir
        except Exception as e:
            predicted_jir = f"# rule_bridge_error: {e}"

        # Evaluate
        if predicted_jir:
            scores = evaluate_jir_prediction(example.target_jir, predicted_jir)
        else:
            scores = AstSlotScores(
                parse_ok=False, valid_ok=False, content_match=False,
                predicate_accuracy=0.0, role_f1=0.0,
                truth_value_accuracy=0.0, expected_literals=0,
                predicted_literals=0, error="empty rule bridge output",
            )

        results.append({
            "id": example.example_id,
            "input": example.input,
            "target_jir": example.target_jir,
            "predicted_jir": predicted_jir,
            "capability": cap,
            "operator": op,
            "hardness": hardness,
            "residual_type": rtype,
            "content_match": scores.content_match,
            "predicate_accuracy": scores.predicate_accuracy,
            "role_f1": scores.role_f1,
            "truth_value_accuracy": scores.truth_value_accuracy,
        })

        # Aggregate
        by_level[cap]["total"] += 1
        by_operator[op]["total"] += 1
        by_residual[rtype]["total"] += 1
        by_level_residual[cap][rtype]["total"] += 1
        if scores.content_match:
            by_level[cap]["match"] += 1
            by_operator[op]["match"] += 1
            by_residual[rtype]["match"] += 1
            by_level_residual[cap][rtype]["match"] += 1

    total = len(examples)
    total_match = sum(1 for r in results if r["content_match"])

    # Build aggregated breakdowns
    level_breakdown = {}
    for cap in sorted(by_level):
        d = by_level[cap]
        level_breakdown[cap] = {
            "total": d["total"], "match": d["match"],
            "rate": d["match"] / max(d["total"], 1),
        }

    residual_breakdown = {}
    for rtype in sorted(by_residual):
        d = by_residual[rtype]
        residual_breakdown[rtype] = {
            "total": d["total"], "match": d["match"],
            "rate": d["match"] / max(d["total"], 1),
        }

    # Level × residual_type cross tab
    cross_tab = {}
    for cap in sorted(by_level_residual):
        cross_tab[cap] = {}
        for rtype in sorted(by_level_residual[cap]):
            d = by_level_residual[cap][rtype]
            cross_tab[cap][rtype] = {
                "total": d["total"], "match": d["match"],
                "rate": d["match"] / max(d["total"], 1),
            }

    return {
        "total": total,
        "content_match": total_match,
        "content_match_rate": total_match / max(total, 1),
        "by_level": level_breakdown,
        "by_residual_type": residual_breakdown,
        "by_level_x_residual": cross_tab,
        "details": results,
    }


def main() -> int:
    data_path = Path("examples/v2_eval_phaseA.jsonl")
    examples = load_jsonl(data_path)
    print(f"Loaded {len(examples)} examples from {data_path}")

    report = run_rule_only_baseline(examples)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Phase A Baseline: Rule-Only Natural→JIR content_match")
    print(f"{'='*60}")
    print(f"Total: {report['total']}")
    print(f"content_match: {report['content_match']}/{report['total']} "
          f"({report['content_match_rate']:.1%})")
    print()

    # By level
    print("By Capability Level:")
    print(f"{'Level':<6} {'Total':>5} {'Match':>5} {'Rate':>8}")
    print("-" * 28)
    for cap in sorted(report["by_level"]):
        d = report["by_level"][cap]
        print(f"{cap:<6} {d['total']:>5} {d['match']:>5} {d['rate']:>7.1%}")
    print()

    # By residual type
    print("By Residual Type:")
    print(f"{'Type':<22} {'Total':>5} {'Match':>5} {'Rate':>8}")
    print("-" * 42)
    for rtype in sorted(report["by_residual_type"]):
        d = report["by_residual_type"][rtype]
        print(f"{rtype:<22} {d['total']:>5} {d['match']:>5} {d['rate']:>7.1%}")
    print()

    # Cross tab
    print("Level × Residual Type (content_match rate):")
    levels = sorted(report["by_level_x_residual"])
    rtypes = sorted(set(
        rt for cap_data in report["by_level_x_residual"].values()
        for rt in cap_data
    ))
    # Header
    print(f"{'Lv':<4}", end="")
    for rt in rtypes:
        print(f"{rt[:8]:>10}", end="")
    print()
    for cap in levels:
        print(f"{cap:<4}", end="")
        for rt in rtypes:
            d = report["by_level_x_residual"][cap].get(rt, {"rate": 0.0})
            print(f"{d['rate']:>9.1%}", end=" ")
        print()

    # Write detailed JSON report
    report_path = Path("docs/reports/phaseA-baseline.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nFull report → {report_path}")

    # Write markdown summary
    md_path = Path("docs/reports/phaseA-baseline.md")
    _write_markdown(report, md_path)
    print(f"Markdown summary → {md_path}")

    return 0


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Rule-Only Natural→JIR Evaluation (Phase A frozen set)",
        "",
        f"**Eval set:** `examples/v2_eval_phaseA.jsonl` (369例・凍結 test set)",
        f"**Parser:** `kotowake.nlp.converter.natural_to_jir()` (規則ブリッジのみ)",
        "",
        "> この数字は **規則のみ**。LLM/NN の数字ではない。",
        "> 凍結 test set は規則パーサのチューニング対象にしないこと（§ freeze in "
        "`docs/eval-set-phaseA-spec.md`）。規則改善は別 dev プールで行う。",
        "",
        "## History",
        "",
        "| 時点 | rule-only content_match | 主な変更 |",
        "|------|------------------------|---------|",
        "| Phase A 初回（規則拡張前） | 2/369 (0.5%) | — |",
        "| Phase B（条件文・例外・質問・様相） | 48/369 (13.0%) | converter の文種別判定・条件解析を追加 |",
        f"| Phase B+（接尾パターン修正） | {report['content_match']}/{report['total']} ({report['content_match_rate']:.1%}) | 最長一致・べき/だろう/とは限らない/かもしれない 修正 |",
        "",
        "旧 golden の「200/200」は JIR→JIR 自己一致を測っていただけで、"
        "自然文→JIR の真の実力ではない。この凍結セットが唯一の north-star。",
        "",
        "## Summary（現在・Phase B 後）",
        "",
        f"- Total examples: **{report['total']}**",
        f"- rule-only content_match: **{report['content_match']}/{report['total']} ({report['content_match_rate']:.1%})**",
        "",
        "## By Capability Level",
        "",
        "| Level | Total | Match | Rate |",
        "|-------|-------|-------|------|",
    ]
    for cap in sorted(report["by_level"]):
        d = report["by_level"][cap]
        lines.append(f"| {cap} | {d['total']} | {d['match']} | {d['rate']:.1%} |")

    lines.extend([
        "",
        "## By Residual Type",
        "",
        "| Type | Total | Match | Rate |",
        "|------|-------|-------|------|",
    ])
    for rtype in sorted(report["by_residual_type"]):
        d = report["by_residual_type"][rtype]
        lines.append(f"| {rtype} | {d['total']} | {d['match']} | {d['rate']:.1%} |")

    lines.extend([
        "",
        "## Key Findings",
        "",
        f"- Rule-only parser achieves **{report['content_match_rate']:.1%}** content_match on the full Phase A set.",
        f"- The `none` residual type (easy — should be solvable by rules) has "
        f"{report['by_residual_type'].get('none', {}).get('rate', 0):.1%} content_match.",
        "- Residual types (`zero_pronoun`, `ni_ambiguity`, `register`, `scramble`, etc.) "
        "represent the gap that NN/LLM must fill.",
        "",
        "## Next Steps",
        "",
        "1. 既存 NN parser を同じセットで測る: `scripts/run_eval_nn.py`（規則 vs NN）。",
        "2. LLM 候補生成を実測: `scripts/phaseC_llm_convert.py`（規則 vs LLM を併記）。",
        "3. residual_type 別の内訳で、規則で稼ぐ範囲と NN/LLM に渡す残差を切り分ける。",
        "",
        "---",
        f"*Generated by `scripts/run_phaseA_baseline.py`*",
    ])

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
