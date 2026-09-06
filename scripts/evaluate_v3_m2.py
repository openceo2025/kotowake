#!/usr/bin/env python3
"""Run the fixed V3-M2 experiment or its private reproducibility worker."""

from __future__ import annotations

import argparse
import sys

from kotowake.v3.representation import RepresentationArm, evaluate_m2
from kotowake.v3.representation.evaluation import _report_to_bytes, _worker_encoding_digest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the fixed V3-M2 role-binding experiment")
    parser.add_argument("--format", choices=("json",))
    parser.add_argument(
        "--_worker-encoding",
        nargs=3,
        metavar=("ARM", "SEED", "CASE_INDEX"),
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments._worker_encoding is not None:
        if arguments.format is not None:
            parser.error("worker mode cannot be combined with --format")
        arm_text, seed_text, case_text = arguments._worker_encoding
        try:
            arm = RepresentationArm(arm_text)
            seed = int(seed_text)
            case_index = int(case_text)
            digest = _worker_encoding_digest(arm, seed, case_index)
        except (TypeError, ValueError) as error:
            parser.error(str(error))
        sys.stdout.write(digest + "\n")
        return 0

    if arguments.format != "json":
        parser.error("normal mode requires --format json")
    sys.stdout.buffer.write(_report_to_bytes(evaluate_m2()) + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
