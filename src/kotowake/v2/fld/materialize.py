"""Safely materialize non-external JFLD artifacts from the pinned manifest."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .manifest import JFLDManifest, ManifestFile, verify_artifact


class MaterializationError(RuntimeError):
    """Raised when a manifest-bound artifact cannot be materialized safely."""


@dataclass(frozen=True)
class MaterializationResult:
    path: str
    status: str
    size: int
    sha256: str


UrlOpener = Callable[..., object]


def select_materializable_files(
    manifest: JFLDManifest,
    *,
    configs: Sequence[str] | None = None,
    splits: Sequence[str] = ("validation",),
) -> tuple[ManifestFile, ...]:
    """Select manifest entries while refusing external-only splits."""

    config_set = set(configs) if configs else set(manifest.selected_configs)
    split_set = set(splits)
    unknown_configs = config_set.difference(manifest.selected_configs)
    unknown_splits = split_set.difference(manifest.selected_splits)
    if unknown_configs:
        raise MaterializationError(f"unknown manifest config(s): {sorted(unknown_configs)}")
    if unknown_splits:
        raise MaterializationError(f"unknown manifest split(s): {sorted(unknown_splits)}")
    external = split_set.intersection(manifest.external_only_splits)
    if external:
        raise MaterializationError(
            "refusing external-only split(s): " + ", ".join(sorted(external))
        )
    selected = tuple(
        item for item in manifest.files if item.config in config_set and item.split in split_set
    )
    if not selected:
        raise MaterializationError("manifest selection is empty")
    return selected


def _destination(root: Path, item: ManifestFile) -> Path:
    root = root.resolve()
    destination = (root / item.path).resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise MaterializationError(f"manifest path escapes materialization root: {item.path}") from exc
    return destination


def _write_verified_download(
    item: ManifestFile,
    destination: Path,
    *,
    opener: UrlOpener = urllib.request.urlopen,
    chunk_size: int = 1024 * 1024,
) -> MaterializationResult:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=str(destination.parent)
    )
    os.close(fd)
    temporary = Path(temporary_name)
    total = 0
    try:
        with opener(item.url, timeout=60) as response, temporary.open("wb") as output:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > item.size:
                    raise MaterializationError(
                        f"download exceeds manifest size for {item.path}: {total}>{item.size}"
                    )
                output.write(chunk)
        check = verify_artifact(temporary, item)
        if not check.ok:
            raise MaterializationError(
                f"download failed manifest verification for {item.path}: "
                f"size_ok={check.size_ok} sha256_ok={check.sha256_ok}"
            )
        if destination.exists():
            raise MaterializationError(f"refusing to overwrite existing file: {destination}")
        os.replace(temporary, destination)
        return MaterializationResult(item.path, "downloaded", item.size, item.sha256)
    finally:
        temporary.unlink(missing_ok=True)


def materialize_files(
    manifest: JFLDManifest,
    root: str | Path,
    *,
    configs: Sequence[str] | None = None,
    splits: Sequence[str] = ("validation",),
    opener: UrlOpener = urllib.request.urlopen,
) -> tuple[MaterializationResult, ...]:
    """Download and verify selected non-external files atomically.

    Existing files are accepted only when they already match the manifest.
    Mismatched files are never overwritten automatically.
    """

    root_path = Path(root)
    results: list[MaterializationResult] = []
    for item in select_materializable_files(manifest, configs=configs, splits=splits):
        destination = _destination(root_path, item)
        if destination.is_file():
            check = verify_artifact(destination, item)
            if not check.ok:
                raise MaterializationError(f"existing file fails manifest verification: {item.path}")
            results.append(MaterializationResult(item.path, "already_verified", item.size, item.sha256))
            continue
        results.append(_write_verified_download(item, destination, opener=opener))
    return tuple(results)


__all__ = [
    "MaterializationError",
    "MaterializationResult",
    "materialize_files",
    "select_materializable_files",
]
