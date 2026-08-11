"""Leak-resistant evaluation-candidate construction.

This module is deliberately separate from the training-corpus gates.  It builds
new evaluation candidates from an explicit authoring specification, assigns
connected semantic families to calibration or internal-test, and compares the
result against hash-only boundary manifests.

The legacy frozen dataset is never opened implicitly.  A custodian must supply
its hash-only boundary manifest, just like the train and existing-dev
manifests.  Missing evidence fails closed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..jir.parser import parse_document
from ..jir.validator import ERROR, validate
from .corpus.provenance import ast_family_id, normalize_text
from .corpus.splits import GroupItem, assign_splits, check_overlap

AUTHORING_SPEC_VERSION = "kotowake.eval-authoring-spec.v1"
EVAL_CANDIDATE_VERSION = "kotowake.eval-candidate.v1"
BOUNDARY_MANIFEST_VERSION = "kotowake.boundary-manifest.v1"
REVIEW_RESPONSE_VERSION = "kotowake.eval-review-response.v1"

CALIBRATION = "calibration"
INTERNAL_TEST = "internal_test"
BLIND_FROZEN_V2 = "blind_frozen_v2"
EVALUATION_SPLITS = (CALIBRATION, INTERNAL_TEST, BLIND_FROZEN_V2)
BOUNDARY_ROLES = ("train", "existing_dev", "frozen")
BOUNDARY_ROLE_VALUES = BOUNDARY_ROLES + ("candidate_dev",)
BOUNDARY_KEYS = (
    "candidate_id",
    "normalized_input",
    "root_example_id",
    "ast_family_id",
)


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical UTF-8 representation used by every commitment."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def boundary_digest(key: str, value: str) -> str:
    """Hash one boundary value with an axis-specific domain separator."""
    if key not in BOUNDARY_KEYS:
        raise ValueError(f"unknown boundary key: {key}")
    normalized = normalize_text(value) if key == "normalized_input" else value.strip()
    if not normalized:
        raise ValueError(f"empty boundary value: {key}")
    # The consumed Phase-A seal predates this module and stores
    # sha256(normalized_input) directly.  Keep that exact, interoperable scheme
    # for this axis.  Opaque IDs use an axis-specific domain separator.
    if key == "normalized_input":
        return "sha256:" + sha256_bytes(normalized.encode("utf-8"))
    payload = f"kotowake-boundary-v1\0{key}\0{normalized}".encode("utf-8")
    return "sha256:" + sha256_bytes(payload)


def _manifest_commitment(payload: Mapping[str, Any]) -> str:
    return "sha256:" + sha256_bytes(canonical_json_bytes(payload))


@dataclass(frozen=True)
class BoundaryManifest:
    """Hash-only membership manifest for one protected dataset boundary."""

    role: str
    dataset_id: str
    record_count: int
    digests: dict[str, tuple[str, ...]]
    axis_unique_counts: dict[str, int]
    axis_duplicate_counts: dict[str, int]
    derivations: dict[str, str]
    source_sha256: str
    schema_version: str = BOUNDARY_MANIFEST_VERSION
    manifest_sha256: str = ""

    def unsigned_jsonable(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "role": self.role,
            "dataset_id": self.dataset_id,
            "record_count": self.record_count,
            "digests": {
                key: list(sorted(self.digests.get(key, ())))
                for key in BOUNDARY_KEYS
            },
            "axis_unique_counts": {
                key: int(self.axis_unique_counts.get(key, 0))
                for key in BOUNDARY_KEYS
            },
            "axis_duplicate_counts": {
                key: int(self.axis_duplicate_counts.get(key, 0))
                for key in BOUNDARY_KEYS
            },
            "derivations": dict(sorted(self.derivations.items())),
            "source_sha256": self.source_sha256,
        }

    def with_commitment(self) -> "BoundaryManifest":
        commitment = _manifest_commitment(self.unsigned_jsonable())
        return replace(self, manifest_sha256=commitment)

    def validate(self) -> tuple[str, ...]:
        problems: list[str] = []
        if self.schema_version != BOUNDARY_MANIFEST_VERSION:
            problems.append("schema_version_mismatch")
        if self.role not in BOUNDARY_ROLE_VALUES:
            problems.append(f"unknown_role:{self.role}")
        if not self.dataset_id:
            problems.append("missing_dataset_id")
        if self.record_count <= 0:
            problems.append("empty_dataset")
        if not self.source_sha256:
            problems.append("missing_source_sha256")
        for key in BOUNDARY_KEYS:
            values = self.digests.get(key, ())
            if not values:
                problems.append(f"missing_digest_axis:{key}")
            unique_count = int(self.axis_unique_counts.get(key, -1))
            duplicate_count = int(self.axis_duplicate_counts.get(key, -1))
            if unique_count != len(set(values)):
                problems.append(f"unique_count_mismatch:{key}")
            if duplicate_count != self.record_count - unique_count:
                problems.append(f"duplicate_count_mismatch:{key}")
            if key not in self.derivations:
                problems.append(f"missing_derivation:{key}")
        expected = _manifest_commitment(self.unsigned_jsonable())
        if self.manifest_sha256 != expected:
            problems.append("manifest_sha256_mismatch")
        return tuple(problems)

    def to_jsonable(self) -> dict[str, Any]:
        result = self.unsigned_jsonable()
        result["manifest_sha256"] = self.manifest_sha256
        return result

    @classmethod
    def from_jsonable(cls, value: Mapping[str, Any]) -> "BoundaryManifest":
        manifest = cls(
            schema_version=str(value.get("schema_version", "")),
            role=str(value.get("role", "")),
            dataset_id=str(value.get("dataset_id", "")),
            record_count=int(value.get("record_count", 0)),
            digests={
                key: tuple(str(item) for item in value.get("digests", {}).get(key, []))
                for key in BOUNDARY_KEYS
            },
            axis_unique_counts={
                key: int(value.get("axis_unique_counts", {}).get(key, -1))
                for key in BOUNDARY_KEYS
            },
            axis_duplicate_counts={
                key: int(value.get("axis_duplicate_counts", {}).get(key, -1))
                for key in BOUNDARY_KEYS
            },
            derivations={
                str(key): str(item)
                for key, item in dict(value.get("derivations", {})).items()
            },
            source_sha256=str(value.get("source_sha256", "")),
            manifest_sha256=str(value.get("manifest_sha256", "")),
        )
        problems = manifest.validate()
        if problems:
            raise ValueError("invalid boundary manifest: " + ", ".join(problems))
        return manifest


def load_boundary_manifest(path: str | Path) -> BoundaryManifest:
    return BoundaryManifest.from_jsonable(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )


def import_consumed_phase_a_seal(path: str | Path) -> BoundaryManifest:
    """Convert the existing hash-only Phase-A seal without reopening gold.

    The source seal contains opaque example/root/family IDs and raw SHA-256
    digests of normalized inputs.  No natural input or target JIR is needed.
    """
    seal_path = Path(path)
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("schema_version") != "frozen-eval-seal.v1":
        raise ValueError("unsupported Phase-A seal schema")
    if seal.get("state") != "consumed":
        raise ValueError("Phase-A seal must be in consumed state")
    boundary = seal.get("boundary", {})
    if not isinstance(boundary, Mapping):
        raise ValueError("Phase-A seal has no boundary object")

    candidate_ids = [str(item) for item in boundary.get("candidate_id", [])]
    root_ids = [str(item) for item in boundary.get("root_example_id", [])]
    families = [str(item) for item in boundary.get("ast_family_id", [])]
    normalized_hashes = [
        str(item) for item in boundary.get("normalized_input_sha256", [])
    ]
    record_count = int(seal.get("record_count", 0))
    for name, values in (
        ("candidate_id", candidate_ids),
        ("root_example_id", root_ids),
        ("ast_family_id", families),
        ("normalized_input_sha256", normalized_hashes),
    ):
        if len(values) != record_count or not all(values):
            raise ValueError(f"Phase-A seal boundary is incomplete: {name}")
    if not all(
        len(value) == 64 and all(char in "0123456789abcdef" for char in value)
        for value in normalized_hashes
    ):
        raise ValueError("Phase-A normalized input digest is malformed")

    manifest = BoundaryManifest(
        role="frozen",
        dataset_id=str(seal.get("dataset_id", "v2_eval_phaseA")),
        record_count=record_count,
        digests={
            "candidate_id": tuple(
                sorted({boundary_digest("candidate_id", item) for item in candidate_ids})
            ),
            "normalized_input": tuple(
                sorted({f"sha256:{item}" for item in normalized_hashes})
            ),
            "root_example_id": tuple(
                sorted({boundary_digest("root_example_id", item) for item in root_ids})
            ),
            "ast_family_id": tuple(
                sorted({boundary_digest("ast_family_id", item) for item in families})
            ),
        },
        axis_unique_counts={
            "candidate_id": len(set(candidate_ids)),
            "normalized_input": len(set(normalized_hashes)),
            "root_example_id": len(set(root_ids)),
            "ast_family_id": len(set(families)),
        },
        axis_duplicate_counts={
            "candidate_id": record_count - len(set(candidate_ids)),
            "normalized_input": record_count - len(set(normalized_hashes)),
            "root_example_id": record_count - len(set(root_ids)),
            "ast_family_id": record_count - len(set(families)),
        },
        derivations={
            "candidate_id": "legacy_example_id_from_consumed_seal",
            "normalized_input": "sha256_of_normalized_input_from_consumed_seal",
            "root_example_id": "legacy_example_id_root_from_consumed_seal",
            "ast_family_id": "canonical_ast_family_from_consumed_seal",
        },
        source_sha256=str(seal.get("dataset_sha256", "")),
    ).with_commitment()
    problems = manifest.validate()
    if problems:
        raise ValueError("invalid converted Phase-A manifest: " + ", ".join(problems))
    return manifest


def _nested_metadata(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("metadata", {})
    return value if isinstance(value, Mapping) else {}


def _row_value(row: Mapping[str, Any], *names: str) -> str:
    metadata = _nested_metadata(row)
    for name in names:
        raw = row.get(name)
        if raw not in (None, ""):
            return str(raw)
        raw = metadata.get(name)
        if raw not in (None, ""):
            return str(raw)
    return ""


def boundary_values_from_row(
    row: Mapping[str, Any],
    *,
    root_fallback: str = "none",
) -> tuple[dict[str, str], dict[str, str]]:
    """Extract all four leak keys and record how each was obtained.

    `root_fallback="id"` is intended only for hand-authored legacy evaluation
    rows whose example ID is their semantic root.  The fallback is recorded in
    the manifest, so it cannot be mistaken for exact lineage provenance.
    """
    values: dict[str, str] = {}
    derivations: dict[str, str] = {}

    identifier = _row_value(row, "candidate_id", "id", "example_id")
    values["candidate_id"] = identifier
    derivations["candidate_id"] = "candidate_id_or_example_id"

    input_text = _row_value(row, "normalized_input", "input", "paraphrase")
    values["normalized_input"] = normalize_text(input_text)
    derivations["normalized_input"] = "normalized_input"

    root = _row_value(row, "root_example_id")
    if root:
        derivations["root_example_id"] = "exact"
    elif root_fallback == "id" and identifier:
        root = identifier
        derivations["root_example_id"] = "example_id_fallback"
    else:
        derivations["root_example_id"] = "missing"
    values["root_example_id"] = root

    family = _row_value(row, "ast_family_id")
    if family:
        derivations["ast_family_id"] = "exact"
    else:
        target_jir = _row_value(row, "target_jir", "gold_jir")
        family = ast_family_id(target_jir) if target_jir else ""
        derivations["ast_family_id"] = "computed_from_target_jir"
    values["ast_family_id"] = family

    return values, derivations


def build_boundary_manifest(
    rows: Iterable[Mapping[str, Any]],
    *,
    role: str,
    dataset_id: str,
    source_sha256: str,
    root_fallback: str = "none",
) -> BoundaryManifest:
    if role not in BOUNDARY_ROLE_VALUES:
        raise ValueError(f"unknown boundary role: {role}")
    if root_fallback not in {"none", "id"}:
        raise ValueError("root_fallback must be 'none' or 'id'")

    digest_sets = {key: set() for key in BOUNDARY_KEYS}
    derivation_sets = {key: set() for key in BOUNDARY_KEYS}
    count = 0
    for count, row in enumerate(rows, start=1):
        values, derivations = boundary_values_from_row(
            row,
            root_fallback=root_fallback,
        )
        missing = [key for key, value in values.items() if not value]
        if missing:
            raise ValueError(
                f"{dataset_id}: row {count} has no values for {', '.join(missing)}"
            )
        for key in BOUNDARY_KEYS:
            digest_sets[key].add(boundary_digest(key, values[key]))
            derivation_sets[key].add(derivations[key])

    if count == 0:
        raise ValueError(f"{dataset_id}: no rows")

    manifest = BoundaryManifest(
        role=role,
        dataset_id=dataset_id,
        record_count=count,
        digests={key: tuple(sorted(values)) for key, values in digest_sets.items()},
        axis_unique_counts={key: len(values) for key, values in digest_sets.items()},
        axis_duplicate_counts={
            key: count - len(values) for key, values in digest_sets.items()
        },
        derivations={
            key: "+".join(sorted(values)) for key, values in derivation_sets.items()
        },
        source_sha256=source_sha256,
    ).with_commitment()
    problems = manifest.validate()
    if problems:
        raise ValueError("invalid generated manifest: " + ", ".join(problems))
    return manifest


@dataclass(frozen=True)
class EvaluationCandidate:
    source_example_id: str
    root_example_id: str
    candidate_id: str
    ast_family_id: str
    input: str
    gold_jir: str
    capability: str
    spec_reference: str
    source_dataset: str
    source_split: str
    eval_split: str = ""
    answer: str = ""
    authoring_method: str = "deterministic_public_spec"
    authoring_actor_id: str = ""
    authoring_session_id: str = ""
    generated_at: str = ""
    mechanical_checks: dict[str, Any] = field(default_factory=dict)
    review_status: str = "pending"
    review_method: str = ""
    review_actor_id: str = ""
    review_session_id: str = ""
    independence_basis: str = ""
    review_notes: str = ""
    review_confidence: float = 0.0
    corpus_tier: str = "quarantine"
    schema_version: str = EVAL_CANDIDATE_VERSION

    @property
    def normalized_input(self) -> str:
        return normalize_text(self.input)

    def validate(self) -> tuple[str, ...]:
        problems: list[str] = []
        required = {
            "source_example_id": self.source_example_id,
            "root_example_id": self.root_example_id,
            "candidate_id": self.candidate_id,
            "ast_family_id": self.ast_family_id,
            "input": self.input,
            "gold_jir": self.gold_jir,
            "capability": self.capability,
            "spec_reference": self.spec_reference,
            "source_dataset": self.source_dataset,
            "source_split": self.source_split,
            "authoring_actor_id": self.authoring_actor_id,
            "authoring_session_id": self.authoring_session_id,
            "generated_at": self.generated_at,
        }
        for name, value in required.items():
            if not value.strip():
                problems.append(f"missing:{name}")
        if self.schema_version != EVAL_CANDIDATE_VERSION:
            problems.append("schema_version_mismatch")
        if "\n" in self.input or "\r" in self.input:
            problems.append("input_contains_newline")
        if self.eval_split and self.eval_split not in set(EVALUATION_SPLITS):
            problems.append(f"unknown_eval_split:{self.eval_split}")
        if self.review_status not in {"pending", "approved", "rejected"}:
            problems.append(f"unknown_review_status:{self.review_status}")
        if not 0.0 <= self.review_confidence <= 1.0:
            problems.append("review_confidence_out_of_range")
        if self.review_status == "rejected" and not self.review_notes.strip():
            problems.append("rejected_without_reason")
        return tuple(problems)

    def boundary_values(self) -> dict[str, str]:
        return {
            "candidate_id": self.candidate_id,
            "normalized_input": self.normalized_input,
            "root_example_id": self.root_example_id,
            "ast_family_id": self.ast_family_id,
        }

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "source_example_id": self.source_example_id,
            "root_example_id": self.root_example_id,
            "ast_family_id": self.ast_family_id,
            "source_dataset": self.source_dataset,
            "source_split": self.source_split,
            "eval_split": self.eval_split,
            "input": self.input,
            "gold_jir": self.gold_jir,
            "answer": self.answer,
            "capability": self.capability,
            "spec_reference": self.spec_reference,
            "authoring_method": self.authoring_method,
            "authoring_actor_id": self.authoring_actor_id,
            "authoring_session_id": self.authoring_session_id,
            "generated_at": self.generated_at,
            "mechanical_checks": dict(self.mechanical_checks),
            "review_status": self.review_status,
            "review_method": self.review_method,
            "review_actor_id": self.review_actor_id,
            "review_session_id": self.review_session_id,
            "independence_basis": self.independence_basis,
            "review_notes": self.review_notes,
            "review_confidence": self.review_confidence,
            "corpus_tier": self.corpus_tier,
        }

    @classmethod
    def from_jsonable(cls, value: Mapping[str, Any]) -> "EvaluationCandidate":
        return cls(
            schema_version=str(value.get("schema_version", "")),
            candidate_id=str(value.get("candidate_id", "")),
            source_example_id=str(value.get("source_example_id", "")),
            root_example_id=str(value.get("root_example_id", "")),
            ast_family_id=str(value.get("ast_family_id", "")),
            source_dataset=str(value.get("source_dataset", "")),
            source_split=str(value.get("source_split", "")),
            eval_split=str(value.get("eval_split", "")),
            input=str(value.get("input", "")),
            gold_jir=str(value.get("gold_jir", "")),
            answer=str(value.get("answer", "")),
            capability=str(value.get("capability", "")),
            spec_reference=str(value.get("spec_reference", "")),
            authoring_method=str(value.get("authoring_method", "")),
            authoring_actor_id=str(value.get("authoring_actor_id", "")),
            authoring_session_id=str(value.get("authoring_session_id", "")),
            generated_at=str(value.get("generated_at", "")),
            mechanical_checks=dict(value.get("mechanical_checks", {})),
            review_status=str(value.get("review_status", "pending")),
            review_method=str(value.get("review_method", "")),
            review_actor_id=str(value.get("review_actor_id", "")),
            review_session_id=str(value.get("review_session_id", "")),
            independence_basis=str(value.get("independence_basis", "")),
            review_notes=str(value.get("review_notes", "")),
            review_confidence=float(value.get("review_confidence", 0.0)),
            corpus_tier=str(value.get("corpus_tier", "quarantine")),
        )


def _stable_id(prefix: str, value: Mapping[str, Any]) -> str:
    return f"{prefix}-{sha256_bytes(canonical_json_bytes(value))[:16]}"


def _mechanical_checks(input_text: str, gold_jir: str) -> dict[str, Any]:
    failures: list[str] = []
    if not input_text.strip():
        failures.append("empty_input")
    if "\n" in input_text or "\r" in input_text:
        failures.append("multiline_input")
    parse_ok = False
    valid_ok = False
    try:
        document = parse_document(gold_jir)
        parse_ok = True
        valid_ok = not any(issue.level == ERROR for issue in validate(document))
        if not valid_ok:
            failures.append("gold_validation_error")
    except Exception:
        failures.append("gold_parse_error")
    family = ast_family_id(gold_jir)
    if not family:
        failures.append("missing_ast_family")
    return {
        "single_line_input": "multiline_input" not in failures,
        "non_empty_input": "empty_input" not in failures,
        "gold_parse_ok": parse_ok,
        "gold_valid_ok": valid_ok,
        "ast_family_present": bool(family),
        "failures": failures,
        "ok": not failures,
    }


def candidates_from_spec(spec: Mapping[str, Any]) -> tuple[EvaluationCandidate, ...]:
    if str(spec.get("schema_version", "")) != AUTHORING_SPEC_VERSION:
        raise ValueError("authoring spec schema mismatch")
    spec_id = str(spec.get("spec_id", "")).strip()
    revision = str(spec.get("revision", "")).strip()
    author_actor = str(spec.get("authoring_actor_id", "")).strip()
    author_session = str(spec.get("authoring_session_id", "")).strip()
    source_documents = spec.get("source_documents", [])
    if not all((spec_id, revision, author_actor, author_session)):
        raise ValueError("authoring spec provenance is incomplete")
    if not isinstance(source_documents, list) or not source_documents:
        raise ValueError("authoring spec must cite public source documents")

    cases = spec.get("cases", [])
    if not isinstance(cases, list) or not cases:
        raise ValueError("authoring spec has no cases")

    candidates: list[EvaluationCandidate] = []
    seen_source_ids: set[str] = set()
    for index, raw in enumerate(cases):
        if not isinstance(raw, Mapping):
            raise ValueError(f"case {index} is not an object")
        source_id = str(raw.get("source_example_id", "")).strip()
        root_key = str(raw.get("root_key", "")).strip()
        input_text = str(raw.get("input", ""))
        gold_jir = str(raw.get("target_jir", ""))
        if source_id in seen_source_ids:
            raise ValueError(f"duplicate source_example_id: {source_id}")
        seen_source_ids.add(source_id)

        family = ast_family_id(gold_jir)
        root_id = _stable_id(
            "evalroot",
            {"spec_id": spec_id, "root_key": root_key},
        ) if root_key else ""
        candidate_id = _stable_id(
            "evalcand",
            {
                "schema_version": EVAL_CANDIDATE_VERSION,
                "spec_id": spec_id,
                "source_example_id": source_id,
                "input": normalize_text(input_text),
                "ast_family_id": family,
            },
        )
        candidate = EvaluationCandidate(
            source_example_id=source_id,
            root_example_id=root_id,
            candidate_id=candidate_id,
            ast_family_id=family,
            input=input_text,
            gold_jir=gold_jir,
            answer=str(raw.get("answer", "")),
            capability=str(raw.get("capability", "")),
            spec_reference=str(raw.get("spec_reference", "")),
            source_dataset=spec_id,
            source_split="public_spec_pool",
            authoring_actor_id=author_actor,
            authoring_session_id=author_session,
            generated_at=revision,
            mechanical_checks=_mechanical_checks(input_text, gold_jir),
        )
        problems = list(candidate.validate())
        if not candidate.mechanical_checks.get("ok", False):
            problems.extend(candidate.mechanical_checks.get("failures", []))
        if problems:
            raise ValueError(
                f"invalid authoring case {source_id or index}: {', '.join(problems)}"
            )
        candidates.append(candidate)

    candidate_ids = [item.candidate_id for item in candidates]
    normalized_inputs = [item.normalized_input for item in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("generated candidate_id values are not globally unique")
    if len(normalized_inputs) != len(set(normalized_inputs)):
        raise ValueError("generated normalized inputs are not globally unique")

    return tuple(sorted(candidates, key=lambda item: item.candidate_id))


def assign_evaluation_splits(
    candidates: Sequence[EvaluationCandidate],
) -> tuple[EvaluationCandidate, ...]:
    items = [
        GroupItem(
            example_id=item.candidate_id,
            root_example_id=item.root_example_id,
            ast_family_id=item.ast_family_id,
            input_text=item.input,
            capability=item.capability,
        )
        for item in candidates
    ]
    assignment = assign_splits(
        items,
        ratios={
            CALIBRATION: 1.0,
            INTERNAL_TEST: 1.0,
            BLIND_FROZEN_V2: 1.0,
        },
    )
    result = tuple(
        replace(item, eval_split=assignment.split_of(item.candidate_id))
        for item in candidates
    )
    counts = {
        split: sum(item.eval_split == split for item in result)
        for split in EVALUATION_SPLITS
    }
    if not all(counts.values()):
        raise ValueError(f"evaluation split is empty: {counts}")

    overlap = check_overlap(
        {
            CALIBRATION: [
                {
                    **item.boundary_values(),
                    "input": item.input,
                }
                for item in result
                if item.eval_split == CALIBRATION
            ],
            INTERNAL_TEST: [
                {
                    **item.boundary_values(),
                    "input": item.input,
                }
                for item in result
                if item.eval_split == INTERNAL_TEST
            ],
            BLIND_FROZEN_V2: [
                {
                    **item.boundary_values(),
                    "input": item.input,
                }
                for item in result
                if item.eval_split == BLIND_FROZEN_V2
            ],
        },
        must_be_disjoint=(
            (CALIBRATION, INTERNAL_TEST),
            (CALIBRATION, BLIND_FROZEN_V2),
            (INTERNAL_TEST, BLIND_FROZEN_V2),
        ),
    )
    if any(overlap.values()):
        raise ValueError(f"evaluation split overlap: {overlap}")
    return result


def _manifest_pair_overlap(
    left: BoundaryManifest,
    right: BoundaryManifest,
) -> dict[str, int]:
    return {
        key: len(set(left.digests[key]) & set(right.digests[key]))
        for key in BOUNDARY_KEYS
        if set(left.digests[key]) & set(right.digests[key])
    }


def enforce_boundary_isolation(
    candidates: Sequence[EvaluationCandidate],
    manifests: Sequence[BoundaryManifest],
) -> dict[str, Any]:
    """Prove pairwise boundary and candidate isolation or fail closed."""
    by_role: dict[str, BoundaryManifest] = {}
    for manifest in manifests:
        problems = manifest.validate()
        if problems:
            raise ValueError(
                f"invalid {manifest.dataset_id} manifest: {', '.join(problems)}"
            )
        if manifest.role in by_role:
            raise ValueError(f"duplicate boundary role: {manifest.role}")
        by_role[manifest.role] = manifest
    missing_roles = sorted(set(BOUNDARY_ROLES) - set(by_role))
    if missing_roles:
        raise ValueError("missing boundary manifests: " + ", ".join(missing_roles))

    boundary_overlap: dict[str, dict[str, int]] = {}
    for left_index, left_role in enumerate(BOUNDARY_ROLES):
        for right_role in BOUNDARY_ROLES[left_index + 1 :]:
            shared = _manifest_pair_overlap(by_role[left_role], by_role[right_role])
            boundary_overlap[f"{left_role}|{right_role}"] = shared
    nonzero_boundary = {
        pair: values for pair, values in boundary_overlap.items() if values
    }
    if nonzero_boundary:
        raise ValueError(f"supplied boundaries already overlap: {nonzero_boundary}")

    candidate_overlap: dict[str, dict[str, int]] = {}
    for role, manifest in by_role.items():
        shared: dict[str, int] = {}
        for key in BOUNDARY_KEYS:
            candidate_digests = {
                boundary_digest(key, item.boundary_values()[key])
                for item in candidates
            }
            count = len(candidate_digests & set(manifest.digests[key]))
            if count:
                shared[key] = count
        candidate_overlap[role] = shared
    nonzero_candidate = {
        role: values for role, values in candidate_overlap.items() if values
    }
    if nonzero_candidate:
        raise ValueError(f"candidate boundary overlap: {nonzero_candidate}")

    return {
        "required_roles": list(BOUNDARY_ROLES),
        "boundary_manifests": {
            role: {
                "dataset_id": by_role[role].dataset_id,
                "manifest_sha256": by_role[role].manifest_sha256,
                "record_count": by_role[role].record_count,
                "derivations": by_role[role].derivations,
            }
            for role in BOUNDARY_ROLES
        },
        "boundary_overlap": boundary_overlap,
        "candidate_overlap": candidate_overlap,
        "all_zero": True,
    }


def load_candidate_jsonl(path: str | Path) -> tuple[EvaluationCandidate, ...]:
    result: list[EvaluationCandidate] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            candidate = EvaluationCandidate.from_jsonable(json.loads(line))
            problems = candidate.validate()
            if problems:
                raise ValueError(f"{path}:{line_no}: {', '.join(problems)}")
            result.append(candidate)
    return tuple(result)


def dump_candidate_jsonl(
    candidates: Iterable[EvaluationCandidate],
    path: str | Path,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for candidate in sorted(candidates, key=lambda item: item.candidate_id):
            handle.write(canonical_json_bytes(candidate.to_jsonable()).decode("utf-8"))
            handle.write("\n")


def apply_review_response(
    candidates: Sequence[EvaluationCandidate],
    response: Mapping[str, Any],
) -> tuple[EvaluationCandidate, ...]:
    """Apply a complete independent response without inventing approval."""
    if str(response.get("schema_version", "")) != REVIEW_RESPONSE_VERSION:
        raise ValueError("review response schema mismatch")
    reviewer = response.get("reviewer", {})
    if not isinstance(reviewer, Mapping):
        raise ValueError("reviewer metadata must be an object")
    method = str(reviewer.get("review_method", "")).strip()
    actor_id = str(reviewer.get("review_actor_id", "")).strip()
    session_id = str(reviewer.get("review_session_id", "")).strip()
    independence = str(reviewer.get("independence_basis", "")).strip()
    if not all((method, actor_id, session_id, independence)):
        raise ValueError("independent reviewer provenance is incomplete")

    raw_verdicts = response.get("verdicts", [])
    if not isinstance(raw_verdicts, list):
        raise ValueError("verdicts must be a list")
    verdicts: dict[str, Mapping[str, Any]] = {}
    for raw in raw_verdicts:
        if not isinstance(raw, Mapping):
            raise ValueError("verdict must be an object")
        candidate_id = str(raw.get("candidate_id", ""))
        if not candidate_id or candidate_id in verdicts:
            raise ValueError(f"duplicate or empty verdict id: {candidate_id}")
        verdicts[candidate_id] = raw

    expected_ids = {item.candidate_id for item in candidates}
    if set(verdicts) != expected_ids:
        missing = sorted(expected_ids - set(verdicts))
        unknown = sorted(set(verdicts) - expected_ids)
        raise ValueError(f"review coverage mismatch: missing={missing}, unknown={unknown}")

    reviewed: list[EvaluationCandidate] = []
    for item in candidates:
        if session_id == item.authoring_session_id:
            raise ValueError(
                f"self-review session is forbidden for {item.candidate_id}"
            )
        raw = verdicts[item.candidate_id]
        verdict = str(raw.get("verdict", "")).upper()
        if verdict not in {"ACCEPT", "REJECT"}:
            raise ValueError(f"unknown verdict for {item.candidate_id}: {verdict}")
        approved = verdict == "ACCEPT"
        reason = str(raw.get("reason", "")).strip()
        confidence = float(raw.get("confidence", 0.0))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"review confidence out of range for {item.candidate_id}"
            )
        if not approved and not reason:
            raise ValueError(f"REJECT requires a reason: {item.candidate_id}")
        reviewed.append(
            replace(
                item,
                review_status="approved" if approved else "rejected",
                review_method=method,
                review_actor_id=actor_id,
                review_session_id=session_id,
                independence_basis=independence,
                review_notes=reason,
                review_confidence=confidence,
                corpus_tier="evaluation_only" if approved else "quarantine",
            )
        )
    return tuple(reviewed)


def independent_review_problems(candidate: EvaluationCandidate) -> tuple[str, ...]:
    problems: list[str] = []
    if candidate.review_status != "approved":
        problems.append("review_not_approved")
    for name in (
        "review_method",
        "review_actor_id",
        "review_session_id",
        "independence_basis",
    ):
        if not str(getattr(candidate, name)).strip():
            problems.append(f"missing:{name}")
    if candidate.review_session_id == candidate.authoring_session_id:
        problems.append("same_authoring_and_review_session")
    if candidate.corpus_tier != "evaluation_only":
        problems.append("not_evaluation_only")
    return tuple(problems)


MIN_INTERNAL_RULE_CORRECT = 299


def assess_internal_gate_capacity(
    candidates: Sequence[EvaluationCandidate],
    rule_predictions: Mapping[str, str],
) -> dict[str, Any]:
    """Check that internal-test can estimate both breaks and fixes.

    No per-example IDs are returned.  The 299 threshold is the rule-of-three
    requirement for a 95% upper bound below 1% after observing zero breaks.
    """
    from ..evaluation.v2 import evaluate_jir_prediction

    internal = [item for item in candidates if item.eval_split == INTERNAL_TEST]
    if not internal:
        raise ValueError("no internal-test candidates")
    for item in internal:
        problems = independent_review_problems(item)
        if problems:
            raise ValueError(
                f"internal candidate is not independently approved: "
                f"{item.candidate_id}: {', '.join(problems)}"
            )
    expected_ids = {item.candidate_id for item in internal}
    if set(rule_predictions) != expected_ids:
        raise ValueError(
            "rule prediction coverage mismatch: "
            f"missing={len(expected_ids - set(rule_predictions))}, "
            f"unknown={len(set(rule_predictions) - expected_ids)}"
        )

    rule_correct = 0
    for item in internal:
        score = evaluate_jir_prediction(
            item.gold_jir,
            rule_predictions[item.candidate_id],
        )
        rule_correct += int(score.content_match)
    rule_wrong = len(internal) - rule_correct
    return {
        "internal_test_total": len(internal),
        "rule_correct": rule_correct,
        "rule_wrong": rule_wrong,
        "minimum_rule_correct": MIN_INTERNAL_RULE_CORRECT,
        "supports_zero_break_one_percent_gate": (
            rule_correct >= MIN_INTERNAL_RULE_CORRECT
        ),
        "supports_fix_rate_estimate": rule_wrong > 0,
        "eligible": rule_correct >= MIN_INTERNAL_RULE_CORRECT and rule_wrong > 0,
        "report_policy": "aggregate_only_no_example_ids",
    }
