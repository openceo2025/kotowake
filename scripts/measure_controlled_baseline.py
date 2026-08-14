"""P4-111G: measure the current rule-only bridge on controlled dev_eval once."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.baseline import (
    BASELINE_VERSION,
    BaselineContractError,
    build_rule_only_predictions,
    grouped_summary,
    load_verified_controlled_eval,
    score_rule_only,
)
from kotowake.v2.fld.scorer import FJLDScoreReport


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _report(
    verified,
    run,
    scored: FJLDScoreReport,
    *,
    gold_path: Path,
    generation_report_path: Path,
    review_report_path: Path,
) -> dict:
    items = scored.items
    by_config = Counter(example.config for example in verified.examples)
    predicted_labels = Counter(item.predicted_label for item in items)
    predicted_query_count = sum(
        len((prediction.get("logic_result") or {}).get("queries", ()))
        for prediction in run.predictions.values()
    )
    return {
        "baseline_version": BASELINE_VERSION,
        "status": "measured",
        "authority": "rule_only",
        "input_contract": {
            "natural_input_only": True,
            "gold_jir_used_for_conversion": False,
            "gold_logic_used_for_conversion": False,
            "training_or_tuning": False,
        },
        "artifacts": {
            "gold": str(gold_path),
            "gold_sha256": verified.source_sha256,
            "generation_report": str(generation_report_path),
            "generation_report_sha256": verified.generation_report_sha256,
            "review_report": str(review_report_path),
            "review_report_sha256": verified.review_report_sha256,
            "dev_eval_count": len(verified.examples),
            "dev_eval_ids_sha256": verified.dev_eval_ids_sha256,
        },
        "scorer": scored.to_jsonable()["scorer_version"],
        "summary": scored.summary.to_jsonable(),
        "coverage": {
            "by_config": dict(sorted(by_config.items())),
            "conversion_failures": len(run.conversion_failures),
            "pipeline_failures": len(run.pipeline_failures),
            "holes_by_config": run.hole_counts,
            "predicted_labels": dict(sorted(predicted_labels.items())),
            "predicted_query_count": predicted_query_count,
            "parse_ok": sum(item.parse_ok for item in items),
            "valid_ok": sum(item.valid_ok for item in items),
            "grounded": sum(item.grounded for item in items),
        },
        "grouped": {
            "config": grouped_summary(verified, run.predictions, field="config"),
            "label": grouped_summary(verified, run.predictions, field="label"),
            "variant": grouped_summary(verified, run.predictions, field="variant"),
        },
        "failures": {
            "conversion": list(run.conversion_failures),
            "pipeline": list(run.pipeline_failures),
            "score_errors": [item.to_jsonable() for item in items if item.error],
        },
        "items": [item.to_jsonable() for item in items],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure rule-only controlled dev_eval")
    parser.add_argument(
        "--gold",
        default="data/benchmarks/controlled/maintenance-v1-surface4.adapted.jsonl",
    )
    parser.add_argument(
        "--generation-report",
        default="data/benchmarks/controlled/maintenance-v1-surface4-report.json",
    )
    parser.add_argument(
        "--review-report",
        default="data/benchmarks/controlled/maintenance-v1-surface4-review.json",
    )
    parser.add_argument(
        "--predictions",
        default="data/benchmarks/controlled/maintenance-v1-surface4-rule-only-dev-eval.jsonl",
    )
    parser.add_argument(
        "--report",
        default="data/benchmarks/controlled/maintenance-v1-surface4-rule-only-report.json",
    )
    args = parser.parse_args(argv)
    gold_path = Path(args.gold)
    generation_report_path = Path(args.generation_report)
    review_report_path = Path(args.review_report)
    prediction_path = Path(args.predictions)
    report_path = Path(args.report)

    try:
        verified = load_verified_controlled_eval(
            gold_path,
            generation_report_path,
            review_report_path,
        )
        run = build_rule_only_predictions(verified.examples)
        scored = score_rule_only(verified, run)
    except BaselineContractError as exc:
        print(f"controlled baseline contract failed: {exc}", file=sys.stderr)
        return 2

    _write_jsonl(prediction_path, list(run.predictions.values()))
    report = _report(
        verified,
        run,
        scored,
        gold_path=gold_path,
        generation_report_path=generation_report_path,
        review_report_path=review_report_path,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(scored.render(show_failures=0))
    print(f"conversion_failures: {len(run.conversion_failures)}")
    print(f"pipeline_failures: {len(run.pipeline_failures)}")
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
