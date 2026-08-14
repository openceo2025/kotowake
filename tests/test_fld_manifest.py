import hashlib
from dataclasses import replace
from pathlib import Path

from kotowake.v2.fld.manifest import (
    load_manifest,
    manifest_digest,
    verify_artifact,
)


ROOT = Path(__file__).resolve().parents[1]


def test_pinned_manifest_has_complete_matrix_and_external_test_boundary():
    manifest = load_manifest(ROOT / "data/benchmarks/jfld/manifest.json")
    assert manifest.dataset == "hitachi-nlp/JFLD"
    assert manifest.dataset_revision == "3dd1d25a00dc0898922d4370c29f761cd63a87e4"
    assert len(manifest.files) == 12
    assert manifest.external_only_splits == ("test",)
    assert manifest_digest(manifest) == manifest_digest(load_manifest(ROOT / "data/benchmarks/jfld/manifest.json"))


def test_manifest_artifact_check_is_size_and_sha256_bound(tmp_path):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"jfld-fixture")
    digest = hashlib.sha256(b"jfld-fixture").hexdigest()
    expected = replace(
        load_manifest(ROOT / "data/benchmarks/jfld/manifest.json").files[0],
        path="artifact.bin",
        sha256=digest,
        size=len(b"jfld-fixture"),
    )
    assert verify_artifact(path, expected).ok
    path.write_bytes(b"tampered")
    assert not verify_artifact(path, expected).ok
