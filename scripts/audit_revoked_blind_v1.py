"""Record why the historical blind-v2 v1 package is revoked.

This command reads only the public rows and manifest.  It demonstrates that
repository-tracked deterministic generators reproduce the supposedly blind
candidate IDs and inputs; it never reads or decrypts gold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.blind_eval import LEGACY_BLIND_PACKAGE_VERSION
from kotowake.v2.eval_boundaries import (
    canonical_json_bytes,
    candidates_from_spec,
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

REVOCATION_VERSION = "kotowake.blind-v2-revocation.v1"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"public row {line_no} is not an object")
            rows.append(value)
    return rows


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(
            json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode(
                "utf-8"
            )
            + b"\n"
        )


def audit(public_path: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != LEGACY_BLIND_PACKAGE_VERSION:
        raise ValueError("expected the legacy blind-v2 v1 manifest")
    supplied_commitment = str(manifest.get("manifest_sha256", ""))
    unsigned_manifest = dict(manifest)
    unsigned_manifest.pop("manifest_sha256", None)
    expected_commitment = "sha256:" + sha256_bytes(
        canonical_json_bytes(unsigned_manifest)
    )
    if supplied_commitment != expected_commitment:
        raise ValueError("legacy manifest commitment mismatch")
    if sha256_file(public_path) != str(manifest.get("public_inputs_sha256", "")):
        raise ValueError("legacy public input hash mismatch")

    rows = _load_jsonl(public_path)
    if len(rows) != int(manifest.get("record_count", -1)):
        raise ValueError("legacy public row count mismatch")
    public_ids = {str(row.get("id", "")) for row in rows}
    public_inputs = {normalize_text(str(row.get("input", ""))) for row in rows}

    builders = (
        build_public_authoring_spec_v1,
        build_public_authoring_spec,
        build_rule_safe_supplement_spec_v1,
        build_rule_safe_supplement_spec,
        build_residual_supplement_spec,
    )
    by_generator: dict[str, dict[str, int]] = {}
    reproduced_ids: set[str] = set()
    reproduced_inputs: set[str] = set()
    for builder in builders:
        spec = builder()
        candidates = candidates_from_spec(spec)
        generated_ids = {candidate.candidate_id for candidate in candidates}
        generated_inputs = {candidate.normalized_input for candidate in candidates}
        matched_ids = public_ids & generated_ids
        matched_inputs = public_inputs & generated_inputs
        spec_id = str(spec.get("spec_id", builder.__name__))
        by_generator[spec_id] = {
            "generated": len(candidates),
            "candidate_id_overlap": len(matched_ids),
            "normalized_input_overlap": len(matched_inputs),
        }
        reproduced_ids.update(matched_ids)
        reproduced_inputs.update(matched_inputs)

    if len(reproduced_ids) != len(rows) or len(reproduced_inputs) != len(rows):
        raise ValueError(
            "legacy compromise proof did not reproduce every public row: "
            f"candidate_id={len(reproduced_ids)}, input={len(reproduced_inputs)}, "
            f"total={len(rows)}"
        )

    unsigned_report: dict[str, Any] = {
        "schema_version": REVOCATION_VERSION,
        "package_id": manifest["package_id"],
        "package_label": manifest["package_label"],
        "state": "revoked_compromised_never_score",
        "reason": (
            "tracked deterministic repository generators reproduce every "
            "public candidate ID and normalized input"
        ),
        "record_count": len(rows),
        "reproduced_candidate_ids": len(reproduced_ids),
        "reproduced_normalized_inputs": len(reproduced_inputs),
        "tracked_generator_evidence": by_generator,
        "legacy_manifest_sha256": supplied_commitment,
        "legacy_manifest_file_sha256": sha256_file(manifest_path),
        "legacy_public_inputs_sha256": sha256_file(public_path),
        "gold_read_or_decrypted": False,
        "successor_requirement": (
            "external authoring and review, non-reconstructible public rows, "
            "bound custody/isolation audit, fresh key and package label"
        ),
    }
    return {
        **unsigned_report,
        "revocation_sha256": "sha256:"
        + sha256_bytes(canonical_json_bytes(unsigned_report)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-inputs", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit(Path(args.public_inputs), Path(args.manifest))
    _exclusive_json(Path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
