"""Regression snapshots for v2 evaluation gates."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .report import CapabilityEvaluationReport, build_capability_report
from .v2 import load_predictions
from ..v2.dataset import V2Example, load_jsonl
from ..v2.pipeline import run_jir_pipeline


@dataclass(frozen=True)
class PipelineSummary:
    total: int
    parse_ok: int
    valid_ok: int
    grounded: int
    query_count: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total": self.total,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "grounded": self.grounded,
            "query_count": self.query_count,
        }

    @property
    def grounded_rate(self) -> float:
        return self.grounded / max(self.total, 1)


@dataclass(frozen=True)
class RegressionSnapshot:
    schema_version: int
    generated_at: str
    git_commit: str
    sources: tuple[str, ...]
    golden: CapabilityEvaluationReport
    pipeline: PipelineSummary
    model: CapabilityEvaluationReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "git_commit": self.git_commit,
            "sources": list(self.sources),
            "golden": self.golden.to_dict(),
            "pipeline": self.pipeline.to_dict(),
            "model": self.model.to_dict() if self.model is not None else None,
        }


def build_snapshot(
    data_paths: list[str | Path],
    *,
    predictions_path: str | Path | None = None,
) -> RegressionSnapshot:
    examples: list[V2Example] = []
    sources: list[str] = []
    for path in data_paths:
        path_obj = Path(path)
        sources.append(str(path_obj))
        examples.extend(load_jsonl(path_obj))

    predictions = load_predictions(predictions_path) if predictions_path else None
    golden_report = build_capability_report(examples)
    model_report = (
        build_capability_report(examples, predictions)
        if predictions is not None
        else None
    )

    return RegressionSnapshot(
        schema_version=1,
        generated_at=datetime.now(timezone.utc).isoformat(),
        git_commit=_git_commit(),
        sources=tuple(sources),
        golden=golden_report,
        pipeline=_pipeline_summary(examples),
        model=model_report,
    )


def compare_snapshot_dicts(
    baseline: dict[str, Any],
    current: dict[str, Any],
) -> tuple[str, ...]:
    issues: list[str] = []
    issues.extend(_compare_summary("golden.overall", baseline, current, ("golden", "overall")))
    issues.extend(_compare_pipeline(baseline, current))
    if baseline.get("model") is not None and current.get("model") is not None:
        issues.extend(_compare_summary("model.overall", baseline, current, ("model", "overall")))
    return tuple(issues)


def _compare_summary(
    label: str,
    baseline: dict[str, Any],
    current: dict[str, Any],
    path: tuple[str, ...],
) -> tuple[str, ...]:
    base = _nested(baseline, path)
    cur = _nested(current, path)
    issues: list[str] = []
    for key in ("parse_ok", "valid_ok", "content_match"):
        if int(cur.get(key, 0)) < int(base.get(key, 0)):
            issues.append(f"{label}.{key} regressed: {cur.get(key)} < {base.get(key)}")
    for key in ("predicate_accuracy", "role_f1", "truth_value_accuracy"):
        if float(cur.get(key, 0.0)) < float(base.get(key, 0.0)):
            issues.append(f"{label}.{key} regressed: {cur.get(key)} < {base.get(key)}")
    return tuple(issues)


def _compare_pipeline(
    baseline: dict[str, Any],
    current: dict[str, Any],
) -> tuple[str, ...]:
    base = dict(baseline.get("pipeline") or {})
    cur = dict(current.get("pipeline") or {})
    issues: list[str] = []
    for key in ("parse_ok", "valid_ok", "grounded", "query_count"):
        if int(cur.get(key, 0)) < int(base.get(key, 0)):
            issues.append(f"pipeline.{key} regressed: {cur.get(key)} < {base.get(key)}")
    return tuple(issues)


def _nested(obj: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    cur: Any = obj
    for key in path:
        cur = cur.get(key, {}) if isinstance(cur, dict) else {}
    return dict(cur)


def _pipeline_summary(examples: list[V2Example]) -> PipelineSummary:
    total = len(examples)
    parse_ok = 0
    valid_ok = 0
    grounded = 0
    query_count = 0
    for example in examples:
        try:
            result = run_jir_pipeline(example.target_jir)
        except Exception:
            continue
        parse_ok += int(result.parse_ok)
        valid_ok += int(result.valid_ok)
        grounded += int(result.grounded)
        query_count += len(result.logic_result.queries)
    return PipelineSummary(total, parse_ok, valid_ok, grounded, query_count)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create and compare KOTOWAKE v2 regression snapshots"
    )
    parser.add_argument("--data", action="append", required=True, help="v2 JSONL data path")
    parser.add_argument("--predictions", help="Optional model prediction JSONL")
    parser.add_argument("--output", help="Write snapshot JSON to this path")
    parser.add_argument("--baseline", help="Compare against an existing snapshot JSON")
    args = parser.parse_args(argv)

    snapshot = build_snapshot(args.data, predictions_path=args.predictions)
    payload = snapshot.to_dict()

    if args.output:
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    if not args.baseline:
        return 0

    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    issues = compare_snapshot_dicts(baseline, payload)
    if issues:
        for issue in issues:
            print(issue)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
