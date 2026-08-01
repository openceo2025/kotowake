"""Materialize independently reviewed evaluation-v2 datasets safely.

The materializer is the final plaintext gate before calibration/internal data
become durable repository artifacts and blind gold moves to the custodian
sealer.  It accepts provenance-rich :class:`EvaluationCandidate` JSONL files,
revalidates independent approval, proves four-axis isolation, and writes a
fresh output directory with exclusive-create semantics.

Blind candidates are never written by this module.  The audit commits only to
their canonical reviewed-source bytes, allowing ``blind_v2.py seal`` to consume
the same custodian-held candidates later.
"""

from __future__ import annotations

import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dataset import V2Example
from .eval_boundaries import (
    BLIND_FROZEN_V2,
    BOUNDARY_KEYS,
    CALIBRATION,
    INTERNAL_TEST,
    BoundaryManifest,
    EvaluationCandidate,
    canonical_json_bytes,
    enforce_boundary_isolation,
    independent_review_problems,
    load_candidate_jsonl,
    sha256_bytes,
    sha256_file,
)

MATERIALIZATION_AUDIT_VERSION = "kotowake.eval-materialization-audit.v1"


@dataclass(frozen=True)
class MaterializedEvaluationPaths:
    calibration_candidates: Path
    calibration_v2: Path
    internal_candidates: Path
    internal_v2: Path
    audit: Path


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical_json_bytes(row) + b"\n" for row in rows)


def _candidate_bytes(candidates: Sequence[EvaluationCandidate]) -> bytes:
    ordered = sorted(candidates, key=lambda item: item.candidate_id)
    return _jsonl_bytes([item.to_jsonable() for item in ordered])


def _v2_rows(candidates: Sequence[EvaluationCandidate]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: item.candidate_id):
        rows.append(
            V2Example.from_jir(
                example_id=candidate.candidate_id,
                input=candidate.input,
                target_jir=candidate.gold_jir,
                answer=candidate.answer,
                metadata={
                    "eval_split": candidate.eval_split,
                    "root_example_id": candidate.root_example_id,
                    "ast_family_id": candidate.ast_family_id,
                    "capability": candidate.capability,
                    "spec_reference": candidate.spec_reference,
                    "review_status": candidate.review_status,
                    "review_method": candidate.review_method,
                    "review_actor_id": candidate.review_actor_id,
                    "review_session_id": candidate.review_session_id,
                    "independence_basis": candidate.independence_basis,
                    "corpus_tier": candidate.corpus_tier,
                },
            ).to_jsonable()
        )
    return rows


def _v2_bytes(candidates: Sequence[EvaluationCandidate]) -> bytes:
    return _jsonl_bytes(_v2_rows(candidates))


def _source_path(path: str | Path) -> str:
    """Return the lexical path committed as reproducible audit evidence."""
    return Path(path).as_posix()


def _source_identity(path: str | Path) -> str:
    """Resolve aliases only for duplicate-source detection, not the audit."""
    return os.path.normcase(str(Path(path).resolve()))


def _audit_source_label(
    *,
    declared_split: str,
    lexical_path: str,
    source_sha256: str,
) -> str:
    """Hide custodian filesystem layout while keeping a unique commitment."""
    if declared_split == BLIND_FROZEN_V2:
        return f"custodian://blind-source/sha256-{source_sha256}"
    return lexical_path


def _load_sources(
    sources: Sequence[str | Path],
    *,
    declared_split: str,
) -> tuple[list[EvaluationCandidate], list[dict[str, Any]]]:
    if not sources:
        raise ValueError(f"no sources declared for {declared_split}")

    normalized_sources = sorted(
        (
            (Path(path), _source_path(path), _source_identity(path))
            for path in sources
        ),
        key=lambda item: (item[1], item[2]),
    )
    source_identities = [item[2] for item in normalized_sources]
    if len(source_identities) != len(set(source_identities)):
        raise ValueError(f"duplicate source path for {declared_split}")

    candidates: list[EvaluationCandidate] = []
    evidence: list[dict[str, Any]] = []
    for path, normalized_path, _identity in normalized_sources:
        rows = list(load_candidate_jsonl(path))
        if not rows:
            raise ValueError(f"empty candidate source for {declared_split}: {path}")
        for candidate in rows:
            if candidate.eval_split != declared_split:
                raise ValueError(
                    "candidate is in the wrong declared split: "
                    f"{candidate.candidate_id}: expected={declared_split}, "
                    f"actual={candidate.eval_split}"
                )
            review_problems = independent_review_problems(candidate)
            if review_problems:
                raise ValueError(
                    f"candidate lacks independent approval {candidate.candidate_id}: "
                    + ", ".join(review_problems)
                )
            checks = candidate.mechanical_checks
            if not isinstance(checks, Mapping) or checks.get("ok") is not True:
                raise ValueError(
                    f"candidate lacks a passing mechanical gate: {candidate.candidate_id}"
                )
        candidates.extend(rows)
        source_sha256 = sha256_file(path)
        evidence.append(
            {
                "role": declared_split,
                "path": _audit_source_label(
                    declared_split=declared_split,
                    lexical_path=normalized_path,
                    source_sha256=source_sha256,
                ),
                "sha256": source_sha256,
                "count": len(rows),
            }
        )
    return candidates, evidence


def _duplicate_axes(
    by_split: Mapping[str, Sequence[EvaluationCandidate]],
) -> dict[str, dict[str, list[str]]]:
    duplicate_values: dict[str, dict[str, list[str]]] = {}
    for axis in BOUNDARY_KEYS:
        occurrences: dict[str, list[str]] = {}
        for split, candidates in by_split.items():
            for candidate in candidates:
                value = candidate.boundary_values()[axis]
                occurrences.setdefault(value, []).append(split)
        duplicates = {
            value: splits
            for value, splits in occurrences.items()
            if len(splits) > 1
        }
        if duplicates:
            duplicate_values[axis] = duplicates
    return duplicate_values


def _split_overlap(
    by_split: Mapping[str, Sequence[EvaluationCandidate]],
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    splits = (CALIBRATION, INTERNAL_TEST, BLIND_FROZEN_V2)
    for left_index, left in enumerate(splits):
        for right in splits[left_index + 1 :]:
            result[f"{left}|{right}"] = {
                axis: len(
                    {
                        item.boundary_values()[axis]
                        for item in by_split[left]
                    }
                    & {
                        item.boundary_values()[axis]
                        for item in by_split[right]
                    }
                )
                for axis in BOUNDARY_KEYS
            }
    return result


def _audit_commitment(unsigned: Mapping[str, Any]) -> str:
    return "sha256:" + sha256_bytes(canonical_json_bytes(unsigned))


def _exclusive_write(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def materialize_evaluation_sets(
    *,
    calibration_sources: Sequence[str | Path],
    internal_sources: Sequence[str | Path],
    blind_sources: Sequence[str | Path],
    boundary_manifests: Sequence[BoundaryManifest],
    output_directory: str | Path,
    dataset_id: str,
) -> MaterializedEvaluationPaths:
    """Validate and materialize final evaluation datasets.

    The output directory itself is exclusive-created.  Calibration and
    internal-test get provenance-rich candidate JSONL plus standard V2 JSONL.
    Blind reviewed source bytes are committed in the audit but not written.
    """
    if not dataset_id.strip():
        raise ValueError("dataset_id is required")

    calibration, calibration_evidence = _load_sources(
        calibration_sources,
        declared_split=CALIBRATION,
    )
    internal, internal_evidence = _load_sources(
        internal_sources,
        declared_split=INTERNAL_TEST,
    )
    blind, blind_evidence = _load_sources(
        blind_sources,
        declared_split=BLIND_FROZEN_V2,
    )
    by_split: dict[str, list[EvaluationCandidate]] = {
        CALIBRATION: calibration,
        INTERNAL_TEST: internal,
        BLIND_FROZEN_V2: blind,
    }

    duplicates = _duplicate_axes(by_split)
    if duplicates:
        summary = {axis: len(values) for axis, values in duplicates.items()}
        raise ValueError(f"global evaluation duplicate axes: {summary}")

    all_candidates = calibration + internal + blind
    boundary_isolation = enforce_boundary_isolation(
        all_candidates,
        boundary_manifests,
    )
    split_overlap = _split_overlap(by_split)
    if any(any(count for count in axes.values()) for axes in split_overlap.values()):
        raise ValueError(f"final evaluation split overlap: {split_overlap}")

    calibration_candidate_bytes = _candidate_bytes(calibration)
    calibration_v2_bytes = _v2_bytes(calibration)
    internal_candidate_bytes = _candidate_bytes(internal)
    internal_v2_bytes = _v2_bytes(internal)
    blind_reviewed_source_bytes = _candidate_bytes(blind)

    filenames = {
        "calibration_candidates": "calibration.candidates.jsonl",
        "calibration_v2": "calibration.v2.jsonl",
        "internal_candidates": "internal_test.candidates.jsonl",
        "internal_v2": "internal_test.v2.jsonl",
        "audit": "materialization-audit.json",
    }
    output_bytes = {
        "calibration_candidates": calibration_candidate_bytes,
        "calibration_v2": calibration_v2_bytes,
        "internal_candidates": internal_candidate_bytes,
        "internal_v2": internal_v2_bytes,
    }
    source_evidence = sorted(
        calibration_evidence + internal_evidence + blind_evidence,
        key=lambda item: (str(item["role"]), str(item["path"])),
    )
    counts = {split: len(by_split[split]) for split in by_split}
    unsigned_audit: dict[str, Any] = {
        "schema_version": MATERIALIZATION_AUDIT_VERSION,
        "dataset_id": dataset_id,
        "record_count": len(all_candidates),
        "split_counts": counts,
        "source_files": source_evidence,
        "global_axis_unique_counts": {
            axis: len(
                {
                    item.boundary_values()[axis]
                    for item in all_candidates
                }
            )
            for axis in BOUNDARY_KEYS
        },
        "split_overlap": split_overlap,
        "boundary_isolation": boundary_isolation,
        "outputs": {
            name: {
                "file": filenames[name],
                "count": (
                    len(calibration)
                    if name.startswith("calibration")
                    else len(internal)
                ),
                "sha256": sha256_bytes(data),
            }
            for name, data in output_bytes.items()
        },
        "blind_custody_commitment": {
            "record_count": len(blind),
            "reviewed_source_sha256": sha256_bytes(blind_reviewed_source_bytes),
        },
        "all_zero": True,
    }
    audit = dict(unsigned_audit)
    audit["audit_sha256"] = _audit_commitment(unsigned_audit)
    audit_bytes = (
        json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n"
    )

    destination = Path(output_directory)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(
            f"refusing to overwrite evaluation materialization: {destination}"
        ) from exc

    paths = MaterializedEvaluationPaths(
        calibration_candidates=destination / filenames["calibration_candidates"],
        calibration_v2=destination / filenames["calibration_v2"],
        internal_candidates=destination / filenames["internal_candidates"],
        internal_v2=destination / filenames["internal_v2"],
        audit=destination / filenames["audit"],
    )
    _exclusive_write(paths.calibration_candidates, calibration_candidate_bytes)
    _exclusive_write(paths.calibration_v2, calibration_v2_bytes)
    _exclusive_write(paths.internal_candidates, internal_candidate_bytes)
    _exclusive_write(paths.internal_v2, internal_v2_bytes)
    _exclusive_write(paths.audit, audit_bytes)
    return paths


def load_materialization_audit(path: str | Path) -> dict[str, Any]:
    """Load and authenticate a materialization audit commitment."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("materialization audit must be an object")
    if value.get("schema_version") != MATERIALIZATION_AUDIT_VERSION:
        raise ValueError("materialization audit schema mismatch")
    supplied = str(value.get("audit_sha256", ""))
    unsigned = dict(value)
    unsigned.pop("audit_sha256", None)
    expected = _audit_commitment(unsigned)
    if not hmac.compare_digest(supplied, expected):
        raise ValueError("materialization audit commitment mismatch")
    return value
