"""P4-111I: independent semantic review of the explicit surface probe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.surface_probe import load_surface_probe, sha256_file
from kotowake.v2.fld.surface_review import review_surface_probe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", default="docs/evaluation/surface-probe-v1.json")
    parser.add_argument("--report", default="docs/reports/v2-p4-111i-independent-review.json")
    args = parser.parse_args(argv)
    probe = Path(args.probe)
    report_path = Path(args.report)
    cases = load_surface_probe(probe)
    review = review_surface_probe(cases)
    report = {
        "schema_version": "kotowake-surface-probe-independent-review.v1",
        "probe": str(probe),
        "probe_sha256": sha256_file(probe),
        "review": review,
        "expected_jir_used_for_derivation": False,
        "gold_used_for_derivation": False,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: review[k] for k in ("total", "matched", "errors", "ok")}, ensure_ascii=False, indent=2))
    print(f"report: {report_path}")
    return 0 if review["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
