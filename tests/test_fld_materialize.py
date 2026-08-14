import hashlib
import io
from dataclasses import replace
from pathlib import Path

import pytest

from kotowake.v2.fld.manifest import load_manifest
from kotowake.v2.fld.materialize import (
    MaterializationError,
    materialize_files,
    select_materializable_files,
)


ROOT = Path(__file__).resolve().parents[1]


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
        return False


def _fixture_manifest(payload: bytes):
    manifest = load_manifest(ROOT / "data/benchmarks/jfld/manifest.json")
    item = next(item for item in manifest.files if item.config == "D3" and item.split == "validation")
    return replace(item, path="D3/validation.parquet", size=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def _manifest_with_fixture(payload: bytes):
    manifest = load_manifest(ROOT / "data/benchmarks/jfld/manifest.json")
    original = next(item for item in manifest.files if item.config == "D3" and item.split == "validation")
    fixture = _fixture_manifest(payload)
    return replace(manifest, files=tuple(fixture if current == original else current for current in manifest.files))


def test_external_test_split_is_refused():
    manifest = load_manifest(ROOT / "data/benchmarks/jfld/manifest.json")
    with pytest.raises(MaterializationError, match="external-only"):
        select_materializable_files(manifest, configs=("D3",), splits=("test",))


def test_download_is_verified_and_atomic(tmp_path):
    payload = b"parquet-fixture"
    manifest = _manifest_with_fixture(payload)

    def opener(_url, timeout):
        assert timeout == 60
        return _Response(payload)

    results = materialize_files(manifest, tmp_path, configs=("D3",), splits=("validation",), opener=opener)
    assert results[0].status == "downloaded"
    assert (tmp_path / "D3/validation.parquet").read_bytes() == payload

    second = materialize_files(manifest, tmp_path, configs=("D3",), splits=("validation",), opener=opener)
    assert second[0].status == "already_verified"


def test_mismatched_existing_file_is_not_overwritten(tmp_path):
    payload = b"parquet-fixture"
    manifest = _manifest_with_fixture(payload)
    destination = tmp_path / "D3/validation.parquet"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"tampered")

    with pytest.raises(MaterializationError, match="fails manifest verification"):
        materialize_files(manifest, tmp_path, configs=("D3",), splits=("validation",), opener=lambda *_args, **_kwargs: _Response(payload))
    assert destination.read_bytes() == b"tampered"
