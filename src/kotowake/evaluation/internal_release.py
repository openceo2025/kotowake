"""One-shot aggregate evaluation for a fresh internal-test release gate.

The calibration split is intentionally not accepted here.  A reviewed
``internal_test`` JSONL is first committed by an immutable manifest.  Starting
the measurement then creates an exclusive receipt *before* any prediction is
scored.  The receipt remains consumed even when evaluation fails, preventing a
failed or unattractive result from being silently rerun with different model
outputs.

Only aggregate rule/override metrics are returned or persisted.  Candidate
IDs, inputs, gold JIR, predictions, and per-example failures are never written
to the report or receipt.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..nlp.converter import natural_to_jir_result
from ..v2.eval_boundaries import (
    INTERNAL_TEST,
    EvaluationCandidate,
    canonical_json_bytes,
    independent_review_problems,
    load_candidate_jsonl,
    sha256_bytes,
    sha256_file,
)
from ..v2.inference_policy import (
    CONSERVATIVE_OVERRIDE_POLICY,
    DEFAULT_PRODUCTION_POLICY,
    rank_candidate_set_for_inference,
)
from ..v2.ranker import Candidate, CandidateSet
from .override import (
    OverrideEvaluationCase,
    OverrideEvaluationEvidence,
    assess_override_release,
    summarize_override_safety,
)
from .v2 import evaluate_jir_prediction

INTERNAL_TEST_MANIFEST_VERSION = "kotowake.internal-test-manifest.v1"
INTERNAL_TEST_RECEIPT_VERSION = "kotowake.internal-test-receipt.v1"
INTERNAL_TEST_REPORT_VERSION = "kotowake.internal-test-report.v1"
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_RESERVED_RULE_CANDIDATE_ID = "rule-bridge"
_BOUNDARY_ROLES = ("train", "existing_dev", "frozen")
_EVALUATION_SPLITS = ("calibration", INTERNAL_TEST, "blind_frozen_v2")
FRESH_INTERNAL_SOURCE_DATASETS = frozenset(
    {
        "kotowake-rule-safe-eval-supplement-20260801-v2",
        "kotowake-residual-eval-supplement-20260801-v1",
        "kotowake-fresh-internal-safety-20260811-v1",
        "kotowake-fresh-internal-safety-20260811-v2",
    }
)
FORBIDDEN_LEGACY_SOURCE_DATASETS = frozenset(
    {
        "kotowake-public-eval-seeds-20260801-v1",
        "kotowake-rule-safe-eval-supplement-20260801-v1",
    }
)
_FORBIDDEN_ALTERNATIVE_KEYS = {
    "expected_ast",
    "expected_jir",
    "gold",
    "gold_ast",
    "gold_jir",
    "target_ast",
    "target_jir",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _commit_bytes(data: bytes) -> str:
    return "sha256:" + sha256_bytes(data)


def _commit_json(value: Any) -> str:
    return _commit_bytes(canonical_json_bytes(value))


def _atomic_new_file(path: Path, data: bytes) -> None:
    """Write a new immutable artifact, refusing every overwrite."""

    path.parent.mkdir(parents=True, exist_ok=True)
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


def _manifest_commitment(unsigned: Mapping[str, Any]) -> str:
    return _commit_json(unsigned)


def _candidate_id_commitment(candidates: Sequence[EvaluationCandidate]) -> str:
    return _commit_json(sorted(candidate.candidate_id for candidate in candidates))


def _review_commitment(candidates: Sequence[EvaluationCandidate]) -> str:
    rows = [
        {
            "candidate_id": candidate.candidate_id,
            "authoring_session_id": candidate.authoring_session_id,
            "review_method": candidate.review_method,
            "review_actor_id": candidate.review_actor_id,
            "review_session_id": candidate.review_session_id,
            "independence_basis": candidate.independence_basis,
            "review_confidence": candidate.review_confidence,
        }
        for candidate in sorted(candidates, key=lambda item: item.candidate_id)
    ]
    return _commit_json(rows)


def _validate_internal_candidates(
    candidates: Sequence[EvaluationCandidate],
    *,
    allowed_source_datasets: Sequence[str],
) -> None:
    if not candidates:
        raise ValueError("internal-test dataset is empty")
    identifiers = [candidate.candidate_id for candidate in candidates]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("internal-test candidate IDs are duplicated")
    allowed = {value.strip() for value in allowed_source_datasets if value.strip()}
    if not allowed:
        raise ValueError("allowed_source_datasets is required")
    forbidden = allowed & FORBIDDEN_LEGACY_SOURCE_DATASETS
    if forbidden:
        raise ValueError("legacy source_dataset is forbidden for internal_test_v2")
    unknown = allowed - FRESH_INTERNAL_SOURCE_DATASETS
    if unknown:
        raise ValueError("source_dataset is not approved for fresh internal_test_v2")
    observed_sources = {candidate.source_dataset for candidate in candidates}
    if observed_sources != allowed:
        raise ValueError(
            "internal-test source_dataset coverage differs from the allowed set"
        )
    for candidate in candidates:
        if candidate.eval_split != INTERNAL_TEST:
            raise ValueError("dataset contains a non-internal_test row")
        problems = independent_review_problems(candidate)
        if problems:
            raise ValueError(
                "dataset contains a row without independent approval: "
                + ", ".join(problems)
            )


def _audit_digest(value: Any) -> str:
    raw = str(value)
    commitment = raw if raw.startswith("sha256:") else "sha256:" + raw
    if not _SHA256.fullmatch(commitment):
        raise ValueError("isolation audit contains an invalid SHA-256 commitment")
    return commitment


def _empty_overlap_mapping(value: Any) -> bool:
    return isinstance(value, Mapping) and all(
        isinstance(item, Mapping) and not item for item in value.values()
    )


def _load_isolation_audit(
    audit_path: str | Path,
    *,
    dataset_path: Path,
    dataset_id: str,
    record_count: int,
) -> tuple[dict[str, Any], dict[str, dict[str, str]], str, str, str]:
    """Validate the combined four-axis isolation audit used for this split."""

    path = Path(audit_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("isolation audit must be an object")
    expected_top_level = {
        "schema_version",
        "dataset_id",
        "record_count",
        "split_counts",
        "source_files",
        "global_axis_unique_counts",
        "split_overlap",
        "boundary_isolation",
        "outputs",
        "blind_custody_commitment",
        "all_zero",
        "audit_sha256",
    }
    if set(raw) != expected_top_level:
        raise ValueError("isolation audit fields do not match the schema")
    if raw.get("schema_version") != "kotowake.eval-materialization-audit.v1":
        raise ValueError("isolation audit schema mismatch")
    supplied_audit_commitment = str(raw.get("audit_sha256", ""))
    unsigned_audit = dict(raw)
    unsigned_audit.pop("audit_sha256", None)
    expected_audit_commitment = _commit_json(unsigned_audit)
    if not _SHA256.fullmatch(supplied_audit_commitment) or not hmac.compare_digest(
        supplied_audit_commitment, expected_audit_commitment
    ):
        raise ValueError("isolation audit self-commitment mismatch")
    if str(raw.get("dataset_id", "")) != dataset_id:
        raise ValueError("isolation audit dataset_id mismatch")
    boundary = raw.get("boundary_isolation", {})
    if not isinstance(boundary, Mapping):
        raise ValueError("isolation audit has no boundary result")
    if raw.get("all_zero") is not True or boundary.get("all_zero") is not True:
        raise ValueError("isolation audit is not all-zero")
    # The materializer calls this aggregate ``record_count``.  Keep the local
    # variable name descriptive of what the four uniqueness counts cover.
    candidate_count = int(raw.get("record_count", -1))
    if candidate_count <= 0:
        raise ValueError("isolation audit candidate count is invalid")
    axis_counts = raw.get("global_axis_unique_counts", {})
    required_axes = {
        "candidate_id",
        "normalized_input",
        "root_example_id",
        "ast_family_id",
    }
    if not isinstance(axis_counts, Mapping) or set(axis_counts) != required_axes:
        raise ValueError("isolation audit four-axis uniqueness is incomplete")
    if any(int(axis_counts[axis]) != candidate_count for axis in required_axes):
        raise ValueError("isolation audit contains a duplicate on a protected axis")
    split_counts = raw.get("split_counts", {})
    if not isinstance(split_counts, Mapping) or set(split_counts) != set(
        _EVALUATION_SPLITS
    ):
        raise ValueError("isolation audit must cover all three evaluation splits")
    if any(int(split_counts[split]) <= 0 for split in _EVALUATION_SPLITS):
        raise ValueError("isolation audit contains an empty evaluation split")
    if int(split_counts[INTERNAL_TEST]) != record_count:
        raise ValueError("isolation audit internal_test count mismatch")
    split_overlap = raw.get("split_overlap", {})
    expected_split_pairs = {
        "calibration|internal_test",
        "calibration|blind_frozen_v2",
        "internal_test|blind_frozen_v2",
    }
    if not isinstance(split_overlap, Mapping) or set(split_overlap) != expected_split_pairs:
        raise ValueError("isolation audit split-overlap matrix is incomplete")
    for pair, axes in split_overlap.items():
        if not isinstance(axes, Mapping) or set(axes) != required_axes:
            raise ValueError(f"isolation audit split pair lacks four axes: {pair}")
        if any(int(axes[axis]) != 0 for axis in required_axes):
            raise ValueError("isolation audit reports cross-split overlap")
    if sum(int(split_counts[split]) for split in _EVALUATION_SPLITS) != candidate_count:
        raise ValueError("isolation audit split counts do not sum to record_count")

    outputs = raw.get("outputs", {})
    if not isinstance(outputs, Mapping):
        raise ValueError("isolation audit has no materialized outputs")
    internal_output = outputs.get("internal_candidates", {})
    if not isinstance(internal_output, Mapping):
        raise ValueError("isolation audit has no internal candidate output")
    if Path(str(internal_output.get("file", ""))).name != dataset_path.name:
        raise ValueError("isolation audit internal output filename mismatch")
    if int(internal_output.get("count", -1)) != record_count:
        raise ValueError("isolation audit internal output count mismatch")
    expected_dataset = "sha256:" + sha256_file(dataset_path)
    if not hmac.compare_digest(
        _audit_digest(internal_output.get("sha256", "")), expected_dataset
    ):
        raise ValueError("isolation audit internal output hash mismatch")

    source_files = raw.get("source_files", [])
    if not isinstance(source_files, list) or not source_files:
        raise ValueError("isolation audit has no ordered source file list")
    normalized_source_order: list[tuple[str, str]] = []
    source_counts: Counter[str] = Counter()
    for item in source_files:
        if not isinstance(item, Mapping):
            raise ValueError("isolation audit source file entry is not an object")
        if not str(item.get("role", "")).strip() or not str(
            item.get("path", "")
        ).strip():
            raise ValueError("isolation audit source file provenance is incomplete")
        role = str(item["role"])
        source_path = str(item["path"])
        if role not in _EVALUATION_SPLITS:
            raise ValueError("isolation audit source file has an unknown role")
        _audit_digest(item.get("sha256", ""))
        count = int(item.get("count", -1))
        if count <= 0:
            raise ValueError("isolation audit source file count is invalid")
        source_counts[role] += count
        normalized_source_order.append((role, source_path))
    if normalized_source_order != sorted(normalized_source_order) or len(
        normalized_source_order
    ) != len(set(normalized_source_order)):
        raise ValueError("isolation audit source file list is not ordered and unique")
    if any(
        source_counts[split] != int(split_counts[split])
        for split in _EVALUATION_SPLITS
    ):
        raise ValueError("isolation audit source counts differ from split counts")
    source_files_commitment = _commit_json(source_files)

    blind_custody = raw.get("blind_custody_commitment", {})
    if not isinstance(blind_custody, Mapping):
        raise ValueError("isolation audit has no blind custody commitment")
    if int(blind_custody.get("record_count", -1)) != int(
        split_counts["blind_frozen_v2"]
    ):
        raise ValueError("isolation audit blind custody count mismatch")
    _audit_digest(blind_custody.get("reviewed_source_sha256", ""))

    expected_outputs = {
        "calibration_candidates",
        "calibration_v2",
        "internal_candidates",
        "internal_v2",
    }
    if set(outputs) != expected_outputs:
        raise ValueError("isolation audit materialized output set is incomplete")
    for name, item in outputs.items():
        if not isinstance(item, Mapping):
            raise ValueError("isolation audit output entry is not an object")
        if not str(item.get("file", "")).strip():
            raise ValueError("isolation audit output filename is empty")
        _audit_digest(item.get("sha256", ""))
        expected_count = (
            int(split_counts[INTERNAL_TEST])
            if name.startswith("internal")
            else int(split_counts["calibration"])
        )
        if int(item.get("count", -1)) != expected_count:
            raise ValueError("isolation audit materialized output count mismatch")
    boundary_overlap = boundary.get("boundary_overlap", {})
    expected_boundary_pairs = {
        "train|existing_dev",
        "train|frozen",
        "existing_dev|frozen",
    }
    if not isinstance(boundary_overlap, Mapping) or set(
        boundary_overlap
    ) != expected_boundary_pairs:
        raise ValueError("isolation audit protected-boundary matrix is incomplete")
    if not _empty_overlap_mapping(boundary_overlap):
        raise ValueError("isolation audit reports protected-boundary overlap")
    candidate_overlap = boundary.get("candidate_overlap", {})
    if not isinstance(candidate_overlap, Mapping) or set(candidate_overlap) != set(
        _BOUNDARY_ROLES
    ):
        raise ValueError("isolation audit candidate-boundary matrix is incomplete")
    if not _empty_overlap_mapping(candidate_overlap):
        raise ValueError("isolation audit reports candidate-boundary overlap")

    boundary_rows = boundary.get("boundary_manifests", {})
    if set(boundary.get("required_roles", ())) != set(_BOUNDARY_ROLES):
        raise ValueError("isolation audit required boundary roles are incomplete")
    if not isinstance(boundary_rows, Mapping) or set(boundary_rows) != set(
        _BOUNDARY_ROLES
    ):
        raise ValueError("isolation audit must commit train/dev/frozen boundaries")
    boundary_commitments: dict[str, dict[str, str]] = {}
    for role in _BOUNDARY_ROLES:
        item = boundary_rows[role]
        if not isinstance(item, Mapping):
            raise ValueError("isolation audit boundary entry must be an object")
        dataset_id = str(item.get("dataset_id", "")).strip()
        if not dataset_id:
            raise ValueError("isolation audit boundary has no dataset_id")
        if int(item.get("record_count", -1)) <= 0:
            raise ValueError("isolation audit boundary count is invalid")
        derivations = item.get("derivations", {})
        if not isinstance(derivations, Mapping) or set(derivations) != required_axes:
            raise ValueError("isolation audit boundary derivations are incomplete")
        boundary_commitments[role] = {
            "dataset_id": dataset_id,
            "manifest_sha256": _audit_digest(item.get("manifest_sha256", "")),
        }
    return (
        raw,
        boundary_commitments,
        "sha256:" + sha256_file(path),
        supplied_audit_commitment,
        source_files_commitment,
    )


def _receipt_name(dataset_sha256: str) -> str:
    if not _SHA256.fullmatch(dataset_sha256):
        raise ValueError("invalid dataset commitment")
    return f"internal-test-{dataset_sha256.removeprefix('sha256:')[:24]}.receipt.json"


def build_internal_test_manifest(
    dataset_path: str | Path,
    *,
    dataset_id: str,
    isolation_audit_path: str | Path,
    allowed_source_datasets: Sequence[str],
) -> dict[str, Any]:
    """Build a manifest for independently approved ``internal_test`` rows."""

    if not dataset_id.strip():
        raise ValueError("dataset_id is required")
    source = Path(dataset_path)
    candidates = load_candidate_jsonl(source)
    requested_sources = tuple(str(item).strip() for item in allowed_source_datasets)
    if not requested_sources or any(not item for item in requested_sources):
        raise ValueError("allowed_source_datasets must contain non-empty values")
    if len(requested_sources) != len(set(requested_sources)):
        raise ValueError("allowed_source_datasets contains duplicates")
    allowed_sources = tuple(sorted(requested_sources))
    _validate_internal_candidates(
        candidates,
        allowed_source_datasets=allowed_sources,
    )
    audit_path = Path(isolation_audit_path)
    (
        _,
        boundary_commitments,
        audit_sha256,
        audit_commitment,
        source_files_commitment,
    ) = _load_isolation_audit(
        audit_path,
        dataset_path=source,
        dataset_id=dataset_id,
        record_count=len(candidates),
    )
    dataset_sha256 = "sha256:" + sha256_file(source)
    unsigned: dict[str, Any] = {
        "schema_version": INTERNAL_TEST_MANIFEST_VERSION,
        "dataset_id": dataset_id,
        "split": INTERNAL_TEST,
        "dataset_file": source.name,
        "dataset_sha256": dataset_sha256,
        "record_count": len(candidates),
        "candidate_ids_sha256": _candidate_id_commitment(candidates),
        "review_provenance_sha256": _review_commitment(candidates),
        "allowed_source_datasets": list(allowed_sources),
        "allowed_source_datasets_sha256": _commit_json(list(allowed_sources)),
        "isolation_audit_file": audit_path.name,
        "isolation_audit_sha256": audit_sha256,
        "isolation_audit_commitment": audit_commitment,
        "isolation_source_files_sha256": source_files_commitment,
        "boundary_manifests": boundary_commitments,
        "one_shot_receipt_name": _receipt_name(dataset_sha256),
        "review_requirement": "independently_reviewed_approved_rows_only",
        "report_policy": "aggregate_only_no_example_failures",
    }
    manifest = dict(unsigned)
    manifest["manifest_sha256"] = _manifest_commitment(unsigned)
    return manifest


def write_internal_test_manifest(
    dataset_path: str | Path,
    *,
    dataset_id: str,
    isolation_audit_path: str | Path,
    allowed_source_datasets: Sequence[str],
    output_path: str | Path,
) -> dict[str, Any]:
    """Create, but never overwrite, an internal-test manifest."""

    manifest = build_internal_test_manifest(
        dataset_path,
        dataset_id=dataset_id,
        isolation_audit_path=isolation_audit_path,
        allowed_source_datasets=allowed_source_datasets,
    )
    payload = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n"
    )
    _atomic_new_file(Path(output_path), payload)
    return manifest


def load_internal_test_manifest(
    manifest_path: str | Path,
    *,
    dataset_path: str | Path,
    isolation_audit_path: str | Path,
) -> tuple[dict[str, Any], tuple[EvaluationCandidate, ...]]:
    """Authenticate a manifest and its exact reviewed dataset, fail closed."""

    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("internal-test manifest must be an object")
    if raw.get("schema_version") != INTERNAL_TEST_MANIFEST_VERSION:
        raise ValueError("internal-test manifest schema mismatch")
    supplied = str(raw.get("manifest_sha256", ""))
    unsigned = dict(raw)
    unsigned.pop("manifest_sha256", None)
    expected = _manifest_commitment(unsigned)
    if not _SHA256.fullmatch(supplied) or not hmac.compare_digest(supplied, expected):
        raise ValueError("internal-test manifest commitment mismatch")
    if str(raw.get("split", "")) != INTERNAL_TEST:
        raise ValueError("internal-test manifest split must be internal_test")
    if not str(raw.get("dataset_id", "")).strip():
        raise ValueError("internal-test manifest has no dataset_id")

    source = Path(dataset_path)
    if str(raw.get("dataset_file", "")) != source.name:
        raise ValueError("internal-test dataset filename mismatch")
    dataset_sha256 = "sha256:" + sha256_file(source)
    if not hmac.compare_digest(str(raw.get("dataset_sha256", "")), dataset_sha256):
        raise ValueError("internal-test dataset hash mismatch")
    expected_receipt_name = _receipt_name(dataset_sha256)
    if str(raw.get("one_shot_receipt_name", "")) != expected_receipt_name:
        raise ValueError("internal-test receipt name mismatch")

    candidates = load_candidate_jsonl(source)
    raw_allowed_sources = raw.get("allowed_source_datasets", [])
    if not isinstance(raw_allowed_sources, list):
        raise ValueError("allowed_source_datasets must be a list")
    allowed_sources = tuple(str(item) for item in raw_allowed_sources)
    if list(allowed_sources) != sorted(set(allowed_sources)):
        raise ValueError("allowed_source_datasets must be sorted and unique")
    if str(raw.get("allowed_source_datasets_sha256", "")) != _commit_json(
        list(allowed_sources)
    ):
        raise ValueError("allowed source_dataset commitment mismatch")
    _validate_internal_candidates(
        candidates,
        allowed_source_datasets=allowed_sources,
    )
    if int(raw.get("record_count", -1)) != len(candidates):
        raise ValueError("internal-test record count mismatch")
    if not hmac.compare_digest(
        str(raw.get("candidate_ids_sha256", "")),
        _candidate_id_commitment(candidates),
    ):
        raise ValueError("internal-test candidate ID commitment mismatch")
    if not hmac.compare_digest(
        str(raw.get("review_provenance_sha256", "")),
        _review_commitment(candidates),
    ):
        raise ValueError("internal-test review commitment mismatch")
    audit_path = Path(isolation_audit_path)
    if str(raw.get("isolation_audit_file", "")) != audit_path.name:
        raise ValueError("isolation audit filename mismatch")
    (
        _,
        boundary_commitments,
        audit_sha256,
        audit_commitment,
        source_files_commitment,
    ) = _load_isolation_audit(
        audit_path,
        dataset_path=source,
        dataset_id=str(raw["dataset_id"]),
        record_count=len(candidates),
    )
    if not hmac.compare_digest(
        str(raw.get("isolation_audit_sha256", "")), audit_sha256
    ):
        raise ValueError("isolation audit commitment mismatch")
    if raw.get("boundary_manifests") != boundary_commitments:
        raise ValueError("protected boundary commitments differ from the audit")
    if str(raw.get("isolation_audit_commitment", "")) != audit_commitment:
        raise ValueError("isolation audit self-commitment differs from the manifest")
    if str(raw.get("isolation_source_files_sha256", "")) != source_files_commitment:
        raise ValueError("isolation source-file commitment differs from the manifest")
    return raw, candidates


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, Mapping):
        if any(str(key).lower() in _FORBIDDEN_ALTERNATIVE_KEYS for key in value):
            return True
        return any(_contains_forbidden_key(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _load_alternatives(
    path: str | Path | None,
    *,
    expected_ids: set[str],
) -> tuple[dict[str, tuple[Candidate, ...]], str]:
    if path is None:
        return {identifier: () for identifier in expected_ids}, _commit_bytes(b"")

    source = Path(path)
    payload = source.read_bytes()
    rows: dict[str, tuple[Candidate, ...]] = {}
    for line_no, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"alternatives row {line_no} is invalid JSON") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"alternatives row {line_no} is not an object")
        if _contains_forbidden_key(raw):
            raise ValueError("alternative candidates must not contain gold/expected JIR")
        identifier = str(raw.get("id", ""))
        if not identifier or identifier in rows:
            raise ValueError("alternative candidate row has an empty or duplicate id")
        raw_candidates = raw.get("candidates", [])
        if not isinstance(raw_candidates, list):
            raise ValueError("alternative candidates must be a list")
        candidates: list[Candidate] = []
        seen_candidate_ids: set[str] = set()
        for item in raw_candidates:
            if not isinstance(item, dict):
                raise ValueError("alternative candidate must be an object")
            candidate_id = str(item.get("candidate_id", ""))
            if candidate_id == _RESERVED_RULE_CANDIDATE_ID:
                raise ValueError("alternative candidate uses the reserved rule ID")
            if candidate_id in seen_candidate_ids:
                raise ValueError("duplicate alternative candidate ID")
            seen_candidate_ids.add(candidate_id)
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError("alternative candidate metadata must be an object")
            candidates.append(
                Candidate(
                    candidate_id=candidate_id,
                    jir=str(item.get("jir", "")),
                    model_score=item.get("model_score"),
                    metadata=dict(metadata),
                )
            )
        rows[identifier] = tuple(candidates)
    if set(rows) != expected_ids:
        raise ValueError(
            "alternative candidate coverage mismatch: "
            f"missing={len(expected_ids - set(rows))}, "
            f"unknown={len(set(rows) - expected_ids)}"
        )
    return rows, _commit_bytes(payload)


def _measurement_id(manifest_sha256: str, alternatives_sha256: str) -> str:
    commitment = _commit_json(
        {
            "manifest_sha256": manifest_sha256,
            "alternatives_sha256": alternatives_sha256,
            "policies": ["rule_only", "conservative_override"],
            "schema_version": INTERNAL_TEST_REPORT_VERSION,
        }
    )
    return "internal-measure-" + commitment.removeprefix("sha256:")[:20]


def measure_internal_test_once(
    *,
    dataset_path: str | Path,
    manifest_path: str | Path,
    isolation_audit_path: str | Path,
    receipt_directory: str | Path,
    report_path: str | Path,
    alternatives_path: str | Path | None = None,
    max_break_rate: float = 0.01,
) -> dict[str, Any]:
    """Measure rule-only and conservative selection exactly once.

    The optional alternatives JSONL has one row per dataset ID and a
    ``candidates`` list.  Missing the file means the current conservative gate
    is measured with no alternative parser attached.  Either way its exact
    byte commitment is recorded before scoring.
    """

    report_destination = Path(report_path)
    if report_destination.exists():
        raise FileExistsError(f"refusing to overwrite report: {report_destination}")

    manifest, candidates = load_internal_test_manifest(
        manifest_path,
        dataset_path=dataset_path,
        isolation_audit_path=isolation_audit_path,
    )
    alternatives, alternatives_sha256 = _load_alternatives(
        alternatives_path,
        expected_ids={candidate.candidate_id for candidate in candidates},
    )
    measurement_id = _measurement_id(
        str(manifest["manifest_sha256"]), alternatives_sha256
    )
    receipt_path = Path(receipt_directory) / str(manifest["one_shot_receipt_name"])
    if report_destination.resolve() == receipt_path.resolve():
        raise ValueError("report and receipt paths must differ")

    receipt = {
        "schema_version": INTERNAL_TEST_RECEIPT_VERSION,
        "status": "claimed",
        "measurement_id": measurement_id,
        "dataset_id": manifest["dataset_id"],
        "split": INTERNAL_TEST,
        "manifest_sha256": manifest["manifest_sha256"],
        "dataset_sha256": manifest["dataset_sha256"],
        "alternatives_sha256": alternatives_sha256,
        "isolation_audit_sha256": manifest["isolation_audit_sha256"],
        "isolation_audit_commitment": manifest["isolation_audit_commitment"],
        "isolation_source_files_sha256": manifest["isolation_source_files_sha256"],
        "boundary_manifests": manifest["boundary_manifests"],
        "allowed_source_datasets": manifest["allowed_source_datasets"],
        "policies": ["rule_only", "conservative_override"],
        "run_nonce": secrets.token_hex(16),
        "started_at": _utc_now(),
        "one_shot_policy": "exclusive_receipt_before_scoring_no_retry_on_failure",
    }
    receipt_bytes = (
        json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n"
    )
    _atomic_new_file(receipt_path, receipt_bytes)
    receipt_sha256 = _commit_bytes(receipt_bytes)

    rule_cases: list[OverrideEvaluationCase] = []
    conservative_cases: list[OverrideEvaluationCase] = []
    gate_reasons: Counter[str] = Counter()
    rejected_alternatives = 0
    try:
        for candidate in candidates:
            conversion = natural_to_jir_result(candidate.input)
            holes = [
                hole.to_jsonable() if hasattr(hole, "to_jsonable") else dict(hole)
                for hole in conversion.holes
            ]
            rule = Candidate(
                candidate_id=_RESERVED_RULE_CANDIDATE_ID,
                jir=conversion.jir,
                metadata={
                    "source": "rule_bridge",
                    "holes": holes,
                    "rule_low_confidence": False,
                },
            )
            candidate_set = CandidateSet(
                example_id=candidate.candidate_id,
                input=candidate.input,
                candidates=(rule,) + alternatives[candidate.candidate_id],
            )
            rule_selection = rank_candidate_set_for_inference(
                candidate_set,
                policy=DEFAULT_PRODUCTION_POLICY,
                rule_candidate_id=_RESERVED_RULE_CANDIDATE_ID,
            )
            conservative_selection = rank_candidate_set_for_inference(
                candidate_set,
                policy=CONSERVATIVE_OVERRIDE_POLICY,
                rule_candidate_id=_RESERVED_RULE_CANDIDATE_ID,
            )
            if rule_selection.best is None or conservative_selection.best is None:
                raise RuntimeError("production policy returned no candidate")

            rule_correct = bool(
                evaluate_jir_prediction(
                    candidate.gold_jir,
                    rule_selection.best.jir,
                ).content_match
            )
            selected_correct = bool(
                evaluate_jir_prediction(
                    candidate.gold_jir,
                    conservative_selection.best.jir,
                ).content_match
            )
            rule_cases.append(
                OverrideEvaluationCase(
                    rule_correct=rule_correct,
                    selected_correct=rule_correct,
                    override_applied=False,
                )
            )
            conservative_cases.append(
                OverrideEvaluationCase(
                    rule_correct=rule_correct,
                    selected_correct=selected_correct,
                    override_applied=conservative_selection.override_applied,
                )
            )
            gate_reasons[conservative_selection.gate.reason.value] += 1
            rejected_alternatives += len(
                conservative_selection.gate.rejected_candidates
            )
    except Exception:
        # Do not reveal which example failed, and deliberately keep the claimed
        # receipt so the untouched set cannot be sampled again.
        raise RuntimeError(
            "internal-test measurement failed after the one-shot receipt was claimed"
        ) from None

    rule_metrics = summarize_override_safety(rule_cases)
    conservative_metrics = summarize_override_safety(conservative_cases)
    evidence = OverrideEvaluationEvidence(
        dataset_id=str(manifest["dataset_id"]),
        split=INTERNAL_TEST,
        manifest_sha256=str(manifest["manifest_sha256"]),
        measurement_receipt_sha256=receipt_sha256,
        measurement_id=measurement_id,
    )
    decision = assess_override_release(
        conservative_metrics,
        evidence=evidence,
        max_break_rate=max_break_rate,
    )
    report: dict[str, Any] = {
        "schema_version": INTERNAL_TEST_REPORT_VERSION,
        "measurement_id": measurement_id,
        "dataset_id": manifest["dataset_id"],
        "split": INTERNAL_TEST,
        "record_count": len(candidates),
        "manifest_sha256": manifest["manifest_sha256"],
        "dataset_sha256": manifest["dataset_sha256"],
        "alternatives_sha256": alternatives_sha256,
        "isolation_audit_sha256": manifest["isolation_audit_sha256"],
        "isolation_audit_commitment": manifest["isolation_audit_commitment"],
        "isolation_source_files_sha256": manifest["isolation_source_files_sha256"],
        "boundary_manifests": manifest["boundary_manifests"],
        "allowed_source_datasets": manifest["allowed_source_datasets"],
        "measurement_receipt_sha256": receipt_sha256,
        "rule_only": {
            "content_match": rule_metrics.rule_correct,
            "content_match_rate": (
                rule_metrics.rule_correct / rule_metrics.total
                if rule_metrics.total
                else 0.0
            ),
            "conditional_safety": rule_metrics.to_jsonable(),
        },
        "conservative_override": {
            "content_match": (
                conservative_metrics.rule_correct
                - conservative_metrics.breaks
                + conservative_metrics.fixes
            ),
            "content_match_rate": (
                (
                    conservative_metrics.rule_correct
                    - conservative_metrics.breaks
                    + conservative_metrics.fixes
                )
                / conservative_metrics.total
                if conservative_metrics.total
                else 0.0
            ),
            "conditional_safety": conservative_metrics.to_jsonable(),
            "gate_reason_counts": dict(sorted(gate_reasons.items())),
            "rejected_alternative_count": rejected_alternatives,
            "release_decision": decision.to_jsonable(),
        },
        "evidence": evidence.to_jsonable(),
        "report_policy": "aggregate_only_no_example_failures",
        "one_shot_policy": "receipt_persists_after_success_or_failure",
    }
    report_bytes = (
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n"
    )
    _atomic_new_file(report_destination, report_bytes)
    return report
