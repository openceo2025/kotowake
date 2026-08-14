"""Export one verified JFLD Parquet artifact to JSONL rows."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.manifest import load_manifest, verify_artifact
from kotowake.v2.fld.materialize import MaterializationError, select_materializable_files


def _load_pyarrow():
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise MaterializationError(
            'Parquet export requires the optional dependency: .venv/bin/python -m pip install -e ".[benchmark]"'
        ) from exc
    return parquet


def export_parquet_rows(
    *,
    manifest_path: str | Path,
    root: str | Path,
    output: str | Path,
    config: str,
    split: str,
    limit: int | None = None,
) -> int:
    manifest = load_manifest(manifest_path)
    selected = select_materializable_files(manifest, configs=(config,), splits=(split,))
    if len(selected) != 1:
        raise MaterializationError("Parquet export requires exactly one manifest file")
    item = selected[0]
    source = Path(root) / item.path
    check = verify_artifact(source, item)
    if not check.ok:
        raise MaterializationError(
            f"source fails manifest verification: {item.path} "
            f"exists={check.exists} size_ok={check.size_ok} sha256_ok={check.sha256_ok}"
        )

    parquet = _load_pyarrow()
    parquet_file = parquet.ParquetFile(source)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".part", dir=str(output_path.parent)
    )
    os.close(fd)
    temporary = Path(temporary_name)
    count = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for batch in parquet_file.iter_batches():
                for row in batch.to_pylist():
                    if limit is not None and count >= limit:
                        break
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    count += 1
                if limit is not None and count >= limit:
                    break
        if count == 0:
            raise MaterializationError(f"source contains no rows: {item.path}")
        os.replace(temporary, output_path)
        return count
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a verified JFLD Parquet file to JSONL")
    parser.add_argument("--manifest", default="data/benchmarks/jfld/manifest.json")
    parser.add_argument("--root", default="data/benchmarks/jfld/files")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        count = export_parquet_rows(
            manifest_path=args.manifest,
            root=args.root,
            output=args.output,
            config=args.config,
            split=args.split,
            limit=args.limit,
        )
    except (OSError, MaterializationError) as exc:
        print(f"Parquet export failed: {exc}", file=sys.stderr)
        return 2
    print(f"exported: {count} rows")
    print(f"output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
