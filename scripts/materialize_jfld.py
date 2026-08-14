"""Materialize selected, non-external JFLD files from the pinned manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.manifest import load_manifest
from kotowake.v2.fld.materialize import MaterializationError, materialize_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify selected non-external JFLD manifest files"
    )
    parser.add_argument("--manifest", default="data/benchmarks/jfld/manifest.json")
    parser.add_argument("--root", default="data/benchmarks/jfld/files")
    parser.add_argument("--config", action="append", dest="configs")
    parser.add_argument(
        "--split",
        action="append",
        dest="splits",
        default=None,
        help="repeatable; test is external-only and is always refused",
    )
    args = parser.parse_args(argv)

    try:
        results = materialize_files(
            load_manifest(args.manifest),
            args.root,
            configs=args.configs or ("D3",),
            splits=tuple(args.splits or ("validation",)),
        )
    except (OSError, MaterializationError) as exc:
        print(f"materialization failed: {exc}", file=sys.stderr)
        return 2
    for result in results:
        print(f"{result.status}: {result.path} ({result.size} bytes, sha256={result.sha256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
