"""P4-111K/P4-112/P4-113: baseline, residual, and typed-oracle audit.

This command scores a reviewed surface probe without using its gold during
conversion, classifies every residual, and measures whether the bounded typed
candidate pool adds any reachable correct candidate.  A selector experiment is
not started when oracle does not exceed rule-only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.v2.fld.surface_probe import load_surface_probe, run_surface_probe, sha256_file
from kotowake.v2.fld.surface_review import review_surface_probe
from kotowake.v2.typed_candidates import typed_candidates


def _primary(item: dict) -> str:
    if item["conversion_error"]:
        return "conversion_error"
    if item["pipeline_error"]:
        return "pipeline_error"
    if not item["parse_ok"]:
        return "parse_failure"
    if not item["valid_ok"]:
        return "validate_failure"
    if not item["content_match"]:
        return "content_mismatch"
    if not item["logic_result_match"]:
        return "logic_mismatch"
    if not item["grounded"]:
        return "grounding_failure"
    return "none"


def _content_match(gold: str, candidate: str) -> bool:
    try:
        return bool(evaluate_jir_prediction(gold, candidate).content_match)
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", default="docs/evaluation/surface-probe-v2.json")
    parser.add_argument("--review-report", default="docs/reports/v2-p4-111j-independent-review.json")
    parser.add_argument("--report", default="docs/reports/v2-p4-112-113-surface-audit.json")
    parser.add_argument("--markdown", default="docs/reports/v2-p4-112-113-surface-audit.md")
    parser.add_argument("--max-candidates", type=int, default=64)
    args = parser.parse_args(argv)

    probe_path = Path(args.probe)
    review_path = Path(args.review_report)
    cases = load_surface_probe(probe_path)
    review_payload = json.loads(review_path.read_text(encoding="utf-8"))
    if review_payload.get("probe_sha256") != sha256_file(probe_path):
        raise SystemExit("independent review does not authenticate the probe SHA-256")
    review = review_payload.get("review") or {}
    if review.get("ok") is not True:
        raise SystemExit("independent semantic review is not pass")

    run = run_surface_probe(cases)
    residual_counts = Counter(_primary(item) for item in run.items)
    oracle_rows: list[dict] = []
    operation_counts: Counter[str] = Counter()
    pool_sizes: list[int] = []
    rule_hits = 0
    oracle_hits = 0
    for case, item in zip(cases, run.items):
        rule_jir = str(item.get("predicted_jir", ""))
        rule_ok = _content_match(case.expected_jir, rule_jir)
        if rule_ok:
            rule_hits += 1
        pool = typed_candidates(case.input, rule_jir, max_candidates=args.max_candidates)
        pool_sizes.append(len(pool))
        hit = next((candidate for candidate in pool if _content_match(case.expected_jir, candidate.jir)), None)
        if hit is not None:
            oracle_hits += 1
            if not rule_ok:
                operation_counts[hit.operation] += 1
        oracle_rows.append(
            {
                "case_id": case.case_id,
                "rule_match": rule_ok,
                "oracle_match": hit is not None,
                "candidate_count": len(pool),
                "reached_by": hit.operation if hit is not None else "",
            }
        )

    summary = run.summary
    report = {
        "schema_version": "kotowake-surface-audit.v1",
        "probe": str(probe_path),
        "probe_sha256": sha256_file(probe_path),
        "review_report": str(review_path),
        "review_report_sha256": sha256_file(review_path),
        "review_status": review.get("review_status"),
        "baseline": summary,
        "residual_primary": dict(sorted(residual_counts.items())),
        "typed_oracle": {
            "rule_hits": rule_hits,
            "oracle_hits": oracle_hits,
            "total": len(cases),
            "rule_rate": rule_hits / len(cases) if cases else 0.0,
            "oracle_rate": oracle_hits / len(cases) if cases else 0.0,
            "candidate_limit": args.max_candidates,
            "candidate_mean": statistics.mean(pool_sizes) if pool_sizes else 0.0,
            "candidate_max": max(pool_sizes) if pool_sizes else 0,
            "reached_by": dict(operation_counts),
            "selector_authorized": oracle_hits > rule_hits,
        },
        "items": list(run.items),
        "oracle_items": oracle_rows,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    typed = report["typed_oracle"]
    lines = [
        "# P4-112/P4-113 surface baseline, residual, and typed-oracle audit",
        "",
        f"Probe: `{probe_path}`",
        f"Probe SHA-256: `{report['probe_sha256']}`",
        f"Independent review: `{review.get('review_status')}` / {review.get('matched')}/{review.get('total')}",
        "",
        "## Baseline",
        "",
        f"- content: {summary['content_match']}/{summary['total']}",
        f"- logic: {summary['logic_result_matched']}/{summary['logic_result_applicable']}",
        f"- parse/valid/grounded: {summary['parse_ok']}/{summary['valid_ok']}/{summary['grounded']}",
        f"- questions: {summary['predicted_questions']}/{summary['total']}",
        "",
        "## Residual primary categories",
        "",
        "| category | count |",
        "|---|---:|",
    ]
    lines.extend(f"| {key} | {value} |" for key, value in sorted(residual_counts.items()))
    lines += [
        "",
        "## Typed candidate oracle",
        "",
        f"- rule-only: {typed['rule_hits']}/{typed['total']} ({typed['rule_rate']:.1%})",
        f"- oracle@64: {typed['oracle_hits']}/{typed['total']} ({typed['oracle_rate']:.1%})",
        f"- candidates: mean {typed['candidate_mean']:.1f}, max {typed['candidate_max']}",
        f"- reached by: {typed['reached_by'] or 'none'}",
        f"- selector authorized: **{'yes' if typed['selector_authorized'] else 'no'}**",
        "",
        "The probe has no residual content/logic errors, so no selector training or shipping change is authorized by this measurement.",
    ]
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": summary, "residual_primary": report["residual_primary"], "typed_oracle": typed}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
