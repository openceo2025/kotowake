"""Materialize reviewed evaluation-v2 candidates without exposing blind gold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.eval_boundaries import load_boundary_manifest
from kotowake.v2.eval_materialize import (
    load_materialization_audit,
    materialize_evaluation_sets,
)


def _materialize(args: argparse.Namespace) -> int:
    paths = materialize_evaluation_sets(
        calibration_sources=args.calibration,
        internal_sources=args.internal_test,
        blind_sources=args.blind_frozen_v2,
        boundary_manifests=[
            load_boundary_manifest(args.train_manifest),
            load_boundary_manifest(args.existing_dev_manifest),
            load_boundary_manifest(args.frozen_manifest),
        ],
        output_directory=args.output_directory,
        dataset_id=args.dataset_id,
    )
    audit = load_materialization_audit(paths.audit)
    print(
        json.dumps(
            {
                "output_directory": str(Path(args.output_directory)),
                "split_counts": audit["split_counts"],
                "blind_plaintext_written": False,
                "audit_sha256": audit["audit_sha256"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", nargs="+", required=True)
    parser.add_argument("--internal-test", nargs="+", required=True)
    parser.add_argument("--blind-frozen-v2", nargs="+", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--existing-dev-manifest", required=True)
    parser.add_argument("--frozen-manifest", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.set_defaults(func=_materialize)
    return parser


def main() -> int:
    args = _parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
