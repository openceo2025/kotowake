"""Pinned source manifest and offline verification for the JFLD benchmark."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


MANIFEST_SCHEMA_VERSION = "jfld-manifest.v1"
JFLD_DATASET = "hitachi-nlp/JFLD"
JFLD_REVISION = "3dd1d25a00dc0898922d4370c29f761cd63a87e4"
JFLD_DATASET_REVISION = JFLD_REVISION
FLD_CORPUS_REVISION = "a14103509a0843f99a1ceb1ae46869615039fd00"
JFLD_DATASET_URL = f"https://huggingface.co/datasets/{JFLD_DATASET}"
JFLD_LICENSE = "CC-BY-4.0"


@dataclass(frozen=True)
class ManifestFile:
    config: str
    split: str
    path: str
    url: str
    sha256: str
    size: int

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "ManifestFile":
        return cls(
            config=str(obj["config"]),
            split=str(obj["split"]),
            path=str(obj["path"]),
            url=str(obj["url"]),
            sha256=str(obj["sha256"]),
            size=int(obj["size"]),
        )

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "split": self.split,
            "path": self.path,
            "url": self.url,
            "sha256": self.sha256,
            "size": self.size,
        }


@dataclass(frozen=True)
class JFLDManifest:
    schema_version: str
    dataset: str
    dataset_revision: str
    dataset_url: str
    corpus_repository: str
    corpus_revision: str
    license: str
    selected_configs: tuple[str, ...]
    selected_splits: tuple[str, ...]
    external_only_splits: tuple[str, ...]
    files: tuple[ManifestFile, ...]

    @classmethod
    def from_jsonable(cls, obj: dict[str, Any]) -> "JFLDManifest":
        manifest = cls(
            schema_version=str(obj["schema_version"]),
            dataset=str(obj["dataset"]),
            dataset_revision=str(obj["dataset_revision"]),
            dataset_url=str(obj["dataset_url"]),
            corpus_repository=str(obj["corpus_repository"]),
            corpus_revision=str(obj["corpus_revision"]),
            license=str(obj["license"]),
            selected_configs=tuple(str(x) for x in obj["selected_configs"]),
            selected_splits=tuple(str(x) for x in obj["selected_splits"]),
            external_only_splits=tuple(str(x) for x in obj["external_only_splits"]),
            files=tuple(ManifestFile.from_jsonable(dict(x)) for x in obj["files"]),
        )
        manifest.validate()
        return manifest

    def to_jsonable(self) -> dict[str, Any]:
            return {
            "schema_version": self.schema_version,
            "dataset": self.dataset,
            "dataset_revision": self.dataset_revision,
            "dataset_url": self.dataset_url,
            "corpus_repository": self.corpus_repository,
            "corpus_revision": self.corpus_revision,
            "license": self.license,
            "selected_configs": list(self.selected_configs),
            "selected_splits": list(self.selected_splits),
            "external_only_splits": list(self.external_only_splits),
            "files": [item.to_jsonable() for item in self.files],
        }

    def validate(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported manifest schema: {self.schema_version}")
        if not self.dataset_revision or len(self.dataset_revision) != 40:
            raise ValueError("dataset_revision must be a full 40-character revision")
        if not self.corpus_revision or len(self.corpus_revision) != 40:
            raise ValueError("corpus_revision must be a full 40-character revision")
        if not self.selected_configs or not self.selected_splits:
            raise ValueError("manifest must select at least one config and split")
        if not set(self.external_only_splits).issubset(self.selected_splits):
            raise ValueError("external_only_splits must be selected splits")
        expected = {
            (config, split)
            for config in self.selected_configs
            for split in self.selected_splits
        }
        actual = {(item.config, item.split) for item in self.files}
        if actual != expected:
            raise ValueError(
                f"manifest file matrix mismatch: expected {sorted(expected)}, got {sorted(actual)}"
            )
        seen_paths: set[str] = set()
        for item in self.files:
            if item.path in seen_paths:
                raise ValueError(f"duplicate manifest path: {item.path}")
            seen_paths.add(item.path)
            if len(item.sha256) != 64 or any(c not in "0123456789abcdef" for c in item.sha256.lower()):
                raise ValueError(f"invalid sha256 for {item.path}")
            if item.size < 0:
                raise ValueError(f"invalid size for {item.path}")


def load_manifest(path: str | Path) -> JFLDManifest:
    with Path(path).open("r", encoding="utf-8") as handle:
        return JFLDManifest.from_jsonable(json.load(handle))


def manifest_digest(manifest: JFLDManifest) -> str:
    payload = json.dumps(
        manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ArtifactCheck:
    path: str
    exists: bool
    size_ok: bool
    sha256_ok: bool
    actual_size: int | None = None
    actual_sha256: str | None = None

    @property
    def ok(self) -> bool:
        return self.exists and self.size_ok and self.sha256_ok

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "exists": self.exists,
            "size_ok": self.size_ok,
            "sha256_ok": self.sha256_ok,
            "actual_size": self.actual_size,
            "actual_sha256": self.actual_sha256,
            "ok": self.ok,
        }


def verify_artifact(path: str | Path, expected: ManifestFile) -> ArtifactCheck:
    artifact = Path(path)
    if not artifact.is_file():
        return ArtifactCheck(expected.path, False, False, False)
    digest = hashlib.sha256()
    size = 0
    with artifact.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    actual = digest.hexdigest()
    return ArtifactCheck(
        path=expected.path,
        exists=True,
        size_ok=size == expected.size,
        sha256_ok=actual == expected.sha256,
        actual_size=size,
        actual_sha256=actual,
    )


def verify_manifest_files(
    manifest: JFLDManifest,
    root: str | Path,
    *,
    allow_missing: bool = False,
) -> tuple[ArtifactCheck, ...]:
    checks = tuple(verify_artifact(Path(root) / item.path, item) for item in manifest.files)
    if not allow_missing:
        missing = [check.path for check in checks if not check.exists]
        if missing:
            raise FileNotFoundError(", ".join(missing))
    return checks


def render_manifest_audit(manifest: JFLDManifest, checks: Iterable[ArtifactCheck]) -> dict[str, Any]:
    checks = tuple(checks)
    return {
        "schema_version": "jfld-manifest-audit.v1",
        "manifest_digest": manifest_digest(manifest),
        "dataset": manifest.dataset,
        "dataset_revision": manifest.dataset_revision,
        "file_count": len(checks),
        "present_count": sum(check.exists for check in checks),
        "verified_count": sum(check.ok for check in checks),
        "checks": [check.to_jsonable() for check in checks],
    }


# FLD is the project name; keep a descriptive alias for callers that refer to
# the benchmark layer by the umbrella project name rather than JFLD.
FLDManifest = JFLDManifest


__all__ = [
    "ArtifactCheck",
    "FLD_CORPUS_REVISION",
    "FLDManifest",
    "JFLD_DATASET",
    "JFLD_DATASET_REVISION",
    "JFLD_DATASET_URL",
    "JFLD_LICENSE",
    "JFLDManifest",
    "JFLD_REVISION",
    "MANIFEST_SCHEMA_VERSION",
    "ManifestFile",
    "load_manifest",
    "manifest_digest",
    "render_manifest_audit",
    "verify_artifact",
    "verify_manifest_files",
]
