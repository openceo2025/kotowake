"""Audit the pinned JFLD manifest without downloading anything."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.manifest import load_manifest, render_manifest_audit, verify_manifest_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify locally materialized files against the pinned JFLD manifest")
    parser.add_argument("--manifest", default="data/benchmarks/jfld/manifest.json")
    parser.add_argument("--root", default="data/benchmarks/jfld/files")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    checks = verify_manifest_files(manifest, args.root, allow_missing=args.allow_missing)
    audit = render_manifest_audit(manifest, checks)
    if args.format == "json":
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    else:
        print(f"dataset: {manifest.dataset}")
        print(f"revision: {manifest.dataset_revision}")
        print(f"manifest_digest: {audit['manifest_digest']}")
        print(f"verified: {audit['verified_count']}/{audit['file_count']}")
        for check in checks:
            print(f"{'OK' if check.ok else 'MISSING/FAIL'} {check.path}")
    return 0 if all(check.ok or (args.allow_missing and not check.exists) for check in checks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
