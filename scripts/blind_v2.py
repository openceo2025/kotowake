"""Seal and consume the fresh blind-frozen-v2 evaluation package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.blind_eval import (
    CANONICAL_RECEIPT_REGISTRY,
    generate_passphrase_file,
    read_passphrase_file,
    score_predictions_once,
    seal_blind_package,
    validate_external_reviewed_source_paths,
)
from kotowake.v2.eval_boundaries import (
    load_boundary_manifest,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _keygen(args: argparse.Namespace) -> int:
    key_path = Path(args.key_file)
    if _is_within(key_path, REPOSITORY_ROOT):
        raise ValueError("blind-v2 key file must be outside the repository")
    generate_passphrase_file(key_path)
    print(json.dumps({"created": True, "key_file_name": key_path.name}))
    return 0


def _seal(args: argparse.Namespace) -> int:
    key_path = Path(args.key_file)
    if _is_within(key_path, REPOSITORY_ROOT):
        raise ValueError("blind-v2 key file must be outside the repository")
    # Reject repository-local plaintext before reading it.  This includes
    # ignored data/ paths and symlinks that resolve back into the checkout.
    candidate_paths = validate_external_reviewed_source_paths(args.candidates)
    manifests = [
        load_boundary_manifest(args.train_manifest),
        load_boundary_manifest(args.existing_dev_manifest),
        load_boundary_manifest(args.frozen_manifest),
    ]
    paths = seal_blind_package(
        reviewed_source_paths=candidate_paths,
        materialization_audit_path=args.materialization_audit,
        boundary_manifests=manifests,
        passphrase=read_passphrase_file(key_path),
        output_directory=args.output_directory,
        package_label=args.package_label,
    )
    print(
        json.dumps(
            {
                "public_inputs": str(paths.public_inputs),
                "sealed_gold": str(paths.sealed_gold),
                "manifest": str(paths.manifest),
                "key_stored": False,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    report = score_predictions_once(
        public_inputs_path=args.public_inputs,
        sealed_gold_path=args.sealed_gold,
        manifest_path=args.manifest,
        predictions_path=args.predictions,
        # Production consumption has one canonical registry.  Local deletion,
        # repository copying, or a different OS principal can still bypass a
        # file-based one-run guard; this is operational, not adversarial,
        # custody enforcement.
        receipt_directory=CANONICAL_RECEIPT_REGISTRY,
        passphrase=read_passphrase_file(args.key_file),
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    keygen = subparsers.add_parser("keygen")
    keygen.add_argument("--key-file", required=True)
    keygen.set_defaults(func=_keygen)

    seal = subparsers.add_parser("seal")
    seal.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help=(
            "one or more independently reviewed blind candidate JSONLs; "
            "each resolved plaintext path must be outside the repository and "
            "the rows are combined only in memory"
        ),
    )
    seal.add_argument("--train-manifest", required=True)
    seal.add_argument("--existing-dev-manifest", required=True)
    seal.add_argument("--frozen-manifest", required=True)
    seal.add_argument(
        "--materialization-audit",
        required=True,
        help=(
            "self-hashed materialization/isolation audit whose blind custody "
            "commitment exactly matches the external candidate sources"
        ),
    )
    seal.add_argument("--key-file", required=True)
    seal.add_argument("--output-directory", required=True)
    seal.add_argument("--package-label", required=True)
    seal.set_defaults(func=_seal)

    run = subparsers.add_parser("run-once")
    run.add_argument("--public-inputs", required=True)
    run.add_argument("--sealed-gold", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--predictions", required=True)
    run.add_argument("--key-file", required=True)
    run.set_defaults(func=_run)
    return parser


def main() -> int:
    args = _parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
