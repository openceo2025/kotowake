import hashlib
from pathlib import Path

import pytest

from kotowake.v2.fld.manifest import load_manifest
from kotowake.v2.fld.materialize import MaterializationError


ROOT = Path(__file__).resolve().parents[1]
pyarrow = pytest.importorskip("pyarrow")
import pyarrow.parquet as parquet


def _write_fixture(path: Path):
    table = pyarrow.table(
        {
            "facts_formula": ["fact1: {A}{a}"],
            "hypothesis_formula": ["{A}{a}"],
            "world_assump_label": ["PROVED"],
            "facts": ["事実"],
            "hypothesis": ["仮説"],
            "proofs": [["fact1 -> hypothesis;"]],
        }
    )
    parquet.write_table(table, path)


def _fixture_manifest(tmp_path: Path):
    manifest = load_manifest(ROOT / "data/benchmarks/jfld/manifest.json")
    source = tmp_path / "D3" / "validation.parquet"
    source.parent.mkdir(parents=True)
    _write_fixture(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    original = next(item for item in manifest.files if item.config == "D3" and item.split == "validation")
    from dataclasses import replace

    item = replace(original, path="D3/validation.parquet", size=source.stat().st_size, sha256=digest)
    return replace(manifest, files=tuple(item if current == original else current for current in manifest.files)), source


def test_export_requires_verified_source(tmp_path):
    from scripts.export_jfld_parquet import export_parquet_rows

    manifest = load_manifest(ROOT / "data/benchmarks/jfld/manifest.json")
    with pytest.raises(MaterializationError, match="source fails manifest verification"):
        export_parquet_rows(
            manifest_path=ROOT / "data/benchmarks/jfld/manifest.json",
            root=tmp_path,
            output=tmp_path / "out.jsonl",
            config="D3",
            split="validation",
        )


def test_export_writes_rows_from_verified_parquet(tmp_path):
    from scripts.export_jfld_parquet import export_parquet_rows

    manifest, source = _fixture_manifest(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    import json

    manifest_path.write_text(json.dumps(manifest.to_jsonable(), ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "out.jsonl"
    assert export_parquet_rows(
        manifest_path=manifest_path,
        root=tmp_path,
        output=output,
        config="D3",
        split="validation",
    ) == 1
    assert '"world_assump_label":"PROVED"' in output.read_text(encoding="utf-8")
