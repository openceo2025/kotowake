"""Audit a sealed blind-v2 package without decrypting its gold.

The audit verifies the public artifact and hashes the ciphertext, then checks
that repository-tracked deterministic evaluation generators cannot reproduce
the externally reviewed source on any isolation axis.  It intentionally never
accepts a key or decrypts the encrypted payload.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.blind_eval import (
    BLIND_PACKAGE_VERSION,
    CANONICAL_RECEIPT_REGISTRY,
    load_blind_manifest,
    validate_external_reviewed_source_paths,
)
from kotowake.v2.eval_boundaries import (
    BOUNDARY_KEYS,
    canonical_json_bytes,
    candidates_from_spec,
    load_candidate_jsonl,
    normalize_text,
    sha256_bytes,
    sha256_file,
)
from kotowake.v2.public_eval_seeds import (
    build_public_authoring_spec,
    build_public_authoring_spec_v1,
    build_residual_supplement_spec,
    build_rule_safe_supplement_spec,
    build_rule_safe_supplement_spec_v1,
)
from kotowake.v2.eval_materialize import load_materialization_audit

AUDIT_VERSION = "kotowake.blind-v2-public-custody-audit.v2"
PUBLIC_FIELD_ALLOWLIST = frozenset(
    {"schema_version", "package_id", "id", "input"}
)


def _load_public(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"public row {line_no} is not an object")
            rows.append(value)
    if not rows:
        raise ValueError("blind-v2 public input is empty")
    return rows


def _tracked_generator_candidates() -> tuple[list[dict[str, Any]], dict[str, int]]:
    builders = (
        build_public_authoring_spec_v1,
        build_public_authoring_spec,
        build_rule_safe_supplement_spec_v1,
        build_rule_safe_supplement_spec,
        build_residual_supplement_spec,
    )
    generated: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for builder in builders:
        spec = builder()
        candidates = candidates_from_spec(spec)
        spec_id = str(spec.get("spec_id", builder.__name__))
        counts[spec_id] = len(candidates)
        generated.extend(
            {
                "candidate_id": candidate.candidate_id,
                "normalized_input": candidate.normalized_input,
                "root_example_id": candidate.root_example_id,
                "ast_family_id": candidate.ast_family_id,
            }
            for candidate in candidates
        )
    return generated, counts


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n"
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)


def audit(
    *,
    public_path: Path,
    sealed_gold_path: Path,
    manifest_path: Path,
    materialization_audit_path: Path,
    reviewed_source_paths: tuple[Path, ...],
) -> dict[str, Any]:
    manifest = load_blind_manifest(manifest_path)
    materialization = load_materialization_audit(materialization_audit_path)
    external_paths = validate_external_reviewed_source_paths(reviewed_source_paths)
    reviewed_candidates = tuple(
        candidate
        for source in external_paths
        for candidate in load_candidate_jsonl(source)
    )
    reviewed_source_bytes = b"".join(
        canonical_json_bytes(candidate.to_jsonable()) + b"\n"
        for candidate in sorted(
            reviewed_candidates,
            key=lambda candidate: candidate.candidate_id,
        )
    )
    reviewed_source_hash = sha256_bytes(reviewed_source_bytes)
    if reviewed_source_hash != str(manifest.get("reviewed_source_sha256", "")):
        raise ValueError("external reviewed source hash does not match manifest")
    if len(reviewed_candidates) != int(manifest.get("record_count", -1)):
        raise ValueError("external reviewed source count does not match manifest")
    rows = _load_public(public_path)
    expected_public_hash = str(manifest.get("public_inputs_sha256", ""))
    observed_public_hash = sha256_file(public_path)
    if observed_public_hash != expected_public_hash:
        raise ValueError("public input hash does not match manifest")
    if len(rows) != int(manifest.get("record_count", -1)):
        raise ValueError("public input count does not match manifest")
    sealed_gold_hash = sha256_file(sealed_gold_path)
    if sealed_gold_hash != str(manifest.get("sealed_gold_sha256", "")):
        raise ValueError("sealed gold hash does not match manifest")
    if public_path.name != str(manifest.get("public_inputs_file", "")):
        raise ValueError("public input filename does not match manifest")
    if sealed_gold_path.name != str(manifest.get("sealed_gold_file", "")):
        raise ValueError("sealed gold filename does not match manifest")

    manifest_materialization = manifest.get("materialization_audit", {})
    if not isinstance(manifest_materialization, Mapping):
        raise ValueError("manifest materialization commitment is malformed")
    materialization_file_hash = sha256_file(materialization_audit_path)
    if materialization_file_hash != str(
        manifest_materialization.get("audit_file_sha256", "")
    ):
        raise ValueError("materialization audit file hash does not match manifest")
    if str(materialization.get("audit_sha256", "")) != str(
        manifest_materialization.get("audit_sha256", "")
    ):
        raise ValueError("materialization audit commitment does not match manifest")
    custody = materialization.get("blind_custody_commitment", {})
    if not isinstance(custody, Mapping):
        raise ValueError("materialization audit lacks blind custody commitment")
    if int(custody.get("record_count", -1)) != len(rows) or str(
        custody.get("reviewed_source_sha256", "")
    ) != str(manifest.get("reviewed_source_sha256", "")):
        raise ValueError("materialization blind custody does not match manifest")

    unexpected_fields = sorted(
        {
            field
            for row in rows
            for field in row
            if field not in PUBLIC_FIELD_ALLOWLIST
        }
    )
    missing_fields = sorted(
        {
            field
            for row in rows
            for field in PUBLIC_FIELD_ALLOWLIST
            if field not in row
        }
    )
    if unexpected_fields or missing_fields:
        raise ValueError(
            "public-row field policy violation: "
            f"unexpected={unexpected_fields}, missing={missing_fields}"
        )
    if any(row["schema_version"] != BLIND_PACKAGE_VERSION for row in rows):
        raise ValueError("public-row schema version mismatch")
    if any(row["package_id"] != manifest["package_id"] for row in rows):
        raise ValueError("public-row package ID mismatch")

    public_ids = {str(row["id"]) for row in rows}
    public_inputs = {normalize_text(str(row["input"])) for row in rows}
    if len(public_ids) != len(rows) or len(public_inputs) != len(rows):
        raise ValueError("public IDs or normalized inputs are duplicated")
    if public_ids != {candidate.candidate_id for candidate in reviewed_candidates}:
        raise ValueError("public IDs do not match the external reviewed source")
    if public_inputs != {
        candidate.normalized_input for candidate in reviewed_candidates
    }:
        raise ValueError("public inputs do not match the external reviewed source")

    generated, generator_counts = _tracked_generator_candidates()
    external_values = {
        key: {candidate.boundary_values()[key] for candidate in reviewed_candidates}
        for key in BOUNDARY_KEYS
    }
    generated_values = {
        key: {str(item[key]) for item in generated}
        for key in BOUNDARY_KEYS
    }
    tracked_overlap = {
        key: len(external_values[key] & generated_values[key])
        for key in BOUNDARY_KEYS
    }
    sealed_isolation = manifest.get("tracked_generator_isolation", {})
    if not isinstance(sealed_isolation, Mapping):
        raise ValueError("manifest lacks tracked-generator isolation evidence")
    if (
        sealed_isolation.get("overlap") != tracked_overlap
        or sealed_isolation.get("tracked_generator_candidate_counts")
        != generator_counts
        or int(sealed_isolation.get("external_record_count", -1))
        != len(reviewed_candidates)
        or str(sealed_isolation.get("external_reviewed_source_sha256", ""))
        != reviewed_source_hash
        or sealed_isolation.get("all_zero") is not True
    ):
        raise ValueError(
            "manifest tracked-generator isolation does not match independent audit"
        )
    receipt_path = CANONICAL_RECEIPT_REGISTRY / str(
        manifest["one_run_receipt_name"]
    )
    all_zero = not any(tracked_overlap.values())
    if not all_zero:
        raise ValueError(
            "tracked generators overlap authoritative blind source: "
            f"{tracked_overlap}"
        )

    unsigned: dict[str, Any] = {
        "schema_version": AUDIT_VERSION,
        "package_id": manifest["package_id"],
        "package_label": manifest["package_label"],
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_file_sha256": sha256_file(manifest_path),
        "record_count": len(rows),
        "public_inputs_sha256": observed_public_hash,
        "sealed_gold_sha256": sealed_gold_hash,
        "materialization_audit_sha256": materialization["audit_sha256"],
        "materialization_audit_file_sha256": materialization_file_hash,
        "reviewed_source_sha256": reviewed_source_hash,
        "public_field_allowlist": sorted(PUBLIC_FIELD_ALLOWLIST),
        "unexpected_public_fields": unexpected_fields,
        "missing_public_fields": missing_fields,
        "tracked_generator_candidate_counts": generator_counts,
        "tracked_generator_exact_overlap": tracked_overlap,
        "sealed_tracked_generator_isolation_sha256": sealed_isolation[
            "audit_sha256"
        ],
        "tracked_generator_reconstructible_public_rows": 0,
        "receipt_present": receipt_path.exists(),
        "gold_decrypted": False,
        "all_zero": all_zero,
    }
    return {
        **unsigned,
        "audit_sha256": "sha256:" + sha256_bytes(canonical_json_bytes(unsigned)),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-inputs", required=True)
    parser.add_argument("--sealed-gold", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--materialization-audit", required=True)
    parser.add_argument("--reviewed-source", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = audit(
        public_path=Path(args.public_inputs),
        sealed_gold_path=Path(args.sealed_gold),
        manifest_path=Path(args.manifest),
        materialization_audit_path=Path(args.materialization_audit),
        reviewed_source_paths=tuple(Path(item) for item in args.reviewed_source),
    )
    _exclusive_json(Path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
