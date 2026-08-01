"""Commit and measure a fresh internal_test dataset exactly once."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.internal_release import (
    measure_internal_test_once,
    write_internal_test_manifest,
)


def _manifest(args: argparse.Namespace) -> int:
    manifest = write_internal_test_manifest(
        args.dataset,
        dataset_id=args.dataset_id,
        isolation_audit_path=args.isolation_audit,
        allowed_source_datasets=args.allowed_source_dataset,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "created": True,
                "dataset_id": manifest["dataset_id"],
                "record_count": manifest["record_count"],
                "manifest_sha256": manifest["manifest_sha256"],
                "report_policy": manifest["report_policy"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    report = measure_internal_test_once(
        dataset_path=args.dataset,
        manifest_path=args.manifest,
        isolation_audit_path=args.isolation_audit,
        alternatives_path=args.alternatives or None,
        receipt_directory=args.receipt_directory,
        report_path=args.report,
        max_break_rate=args.max_break_rate,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--dataset", required=True)
    manifest.add_argument("--dataset-id", required=True)
    manifest.add_argument("--isolation-audit", required=True)
    manifest.add_argument(
        "--allowed-source-dataset",
        action="append",
        required=True,
        help="repeat once for each approved fresh source_dataset",
    )
    manifest.add_argument("--output", required=True)
    manifest.set_defaults(func=_manifest)

    run = subparsers.add_parser("run-once")
    run.add_argument("--dataset", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--isolation-audit", required=True)
    run.add_argument("--alternatives", default="")
    run.add_argument("--receipt-directory", required=True)
    run.add_argument("--report", required=True)
    run.add_argument("--max-break-rate", type=float, default=0.01)
    run.set_defaults(func=_run)
    return parser


def main() -> int:
    args = _parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
