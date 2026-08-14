"""P4-111H: audit and run the explicit natural-surface contract probe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.surface_probe import (
    SurfaceProbeContractError,
    audit_surface_probe,
    load_surface_probe,
    run_surface_probe,
    sha256_file,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and run the P4-111H surface probe")
    parser.add_argument(
        "--probe",
        default="docs/evaluation/surface-probe-v1.json",
        help="explicit probe JSON; this is not a generated corpus",
    )
    parser.add_argument(
        "--report",
        default="docs/reports/v2-p4-111h-surface-probe.json",
    )
    args = parser.parse_args(argv)
    probe_path = Path(args.probe)
    report_path = Path(args.report)
    try:
        cases = load_surface_probe(probe_path)
        contract = audit_surface_probe(cases)
        if not contract["ok"]:
            print(json.dumps(contract, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        run = run_surface_probe(cases)
    except SurfaceProbeContractError as exc:
        print(f"surface probe contract failed: {exc}", file=sys.stderr)
        return 2

    report = {
        "probe": str(probe_path),
        "probe_sha256": sha256_file(probe_path),
        "contract": contract,
        "review_status": "mechanical_contract_only",
        "measurement": {
            "converter": "kotowake.nlp.converter.natural_to_jir_result",
            "gold_jir_used_for_conversion": False,
            "gold_logic_used_for_conversion": False,
            "training_or_tuning": False,
            "summary": run.summary,
            "items": list(run.items),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run.summary, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
