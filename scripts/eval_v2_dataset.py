"""Build isolated calibration/internal/blind-v2 candidate datasets.

Examples (run in WSL2):

    .venv/bin/python scripts/eval_v2_dataset.py draft-spec \
      --output data/evaluation_v2/public-spec-draft.json

    .venv/bin/python scripts/eval_v2_dataset.py import-phase-a-seal \
      --seal docs/reports/v2-eval-phaseA-seal.json \
      --output data/evaluation_v2/boundaries/frozen-phaseA.boundary.json

All generated dataset files are versioned/exclusive-create.  No command opens
the legacy frozen JSONL implicitly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset import V2Example
from kotowake.v2.eval_boundaries import (
    BLIND_FROZEN_V2,
    CALIBRATION,
    EVALUATION_SPLITS,
    INTERNAL_TEST,
    BoundaryManifest,
    EvaluationCandidate,
    apply_review_response,
    assess_internal_gate_capacity,
    assign_evaluation_splits,
    build_boundary_manifest,
    candidates_from_spec,
    canonical_json_bytes,
    dump_candidate_jsonl,
    enforce_boundary_isolation,
    import_consumed_phase_a_seal,
    load_boundary_manifest,
    load_candidate_jsonl,
    sha256_bytes,
    sha256_file,
)
from kotowake.v2.public_eval_seeds import (
    build_public_authoring_spec,
    build_public_authoring_spec_v1,
    build_residual_supplement_spec,
    build_rule_safe_supplement_spec,
)


def _write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_new(
        path,
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n",
    )


def _load_rows(path: Path, *, tier: str = "") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: row is not an object")
            if tier:
                metadata = value.get("metadata", {})
                metadata = metadata if isinstance(metadata, dict) else {}
                actual = str(value.get("corpus_tier", metadata.get("corpus_tier", "")))
                if actual != tier:
                    continue
            rows.append(value)
    return rows


def _manifest_command(args: argparse.Namespace) -> int:
    sources = [Path(item) for item in args.input]
    rows: list[dict[str, Any]] = []
    for source in sources:
        rows.extend(_load_rows(source, tier=args.tier))
    source_hashes = [sha256_file(source) for source in sources]
    combined_source_sha256 = (
        source_hashes[0]
        if len(source_hashes) == 1
        else sha256_bytes(canonical_json_bytes(source_hashes))
    )
    manifest = build_boundary_manifest(
        rows,
        role=args.role,
        dataset_id=args.dataset_id,
        source_sha256=combined_source_sha256,
        root_fallback=args.root_fallback,
    )
    if args.verify_export:
        export_path = Path(args.verify_export)
        export_rows = _load_rows(export_path)
        exported = build_boundary_manifest(
            export_rows,
            role=args.role,
            dataset_id=args.dataset_id + "-export-verification",
            source_sha256=sha256_file(export_path),
            root_fallback="id",
        )
        if manifest.record_count != exported.record_count:
            raise ValueError(
                "lineage/export record count mismatch: "
                f"{manifest.record_count} != {exported.record_count}"
            )
        for key in ("candidate_id", "normalized_input", "ast_family_id"):
            if set(manifest.digests[key]) != set(exported.digests[key]):
                raise ValueError(f"lineage/export boundary mismatch: {key}")
        derivations = dict(manifest.derivations)
        for key in ("candidate_id", "normalized_input", "ast_family_id"):
            derivations[key] += "+verified_against_active_export"
        manifest = replace(
            manifest,
            source_sha256=sha256_file(export_path),
            derivations=derivations,
            manifest_sha256="",
        ).with_commitment()
    _write_new_json(Path(args.output), manifest.to_jsonable())
    print(
        json.dumps(
            {
                "output": args.output,
                "role": manifest.role,
                "record_count": manifest.record_count,
                "axis_unique_counts": manifest.axis_unique_counts,
                "axis_duplicate_counts": manifest.axis_duplicate_counts,
                "manifest_sha256": manifest.manifest_sha256,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _import_phase_a_command(args: argparse.Namespace) -> int:
    manifest = import_consumed_phase_a_seal(args.seal)
    _write_new_json(Path(args.output), manifest.to_jsonable())
    print(
        json.dumps(
            {
                "output": args.output,
                "record_count": manifest.record_count,
                "manifest_sha256": manifest.manifest_sha256,
                "legacy_dataset_sha256": manifest.source_sha256,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _draft_spec_command(args: argparse.Namespace) -> int:
    builders = {
        "current": build_public_authoring_spec,
        "legacy-v1": build_public_authoring_spec_v1,
        "residual-supplement": build_residual_supplement_spec,
        "rule-safe-supplement": build_rule_safe_supplement_spec,
    }
    spec = builders[args.kind]()
    _write_new_json(Path(args.output), spec)
    print(
        json.dumps(
            {
                "output": args.output,
                "candidate_count": len(spec["cases"]),
                "review_status": "pending",
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _split_counts(candidates: Iterable[EvaluationCandidate]) -> dict[str, int]:
    counts = Counter(item.eval_split for item in candidates)
    return {split: counts[split] for split in EVALUATION_SPLITS}


def _build_command(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    candidates = assign_evaluation_splits(candidates_from_spec(spec))
    manifests = [
        load_boundary_manifest(args.train_manifest),
        load_boundary_manifest(args.existing_dev_manifest),
        load_boundary_manifest(args.frozen_manifest),
    ]
    isolation = enforce_boundary_isolation(candidates, manifests)

    output_dir = Path(args.output_directory)
    outputs = {
        split: output_dir / f"{split}.pending.jsonl"
        for split in EVALUATION_SPLITS
    }
    audit_path = output_dir / "build-audit.json"
    for path in (*outputs.values(), audit_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite: {path}")
    for split, path in outputs.items():
        dump_candidate_jsonl(
            (item for item in candidates if item.eval_split == split),
            path,
        )

    audit = {
        "schema_version": "kotowake.eval-build-audit.v1",
        "spec_id": str(spec.get("spec_id", "")),
        "spec_sha256": sha256_file(args.spec),
        "candidate_count": len(candidates),
        "split_counts": _split_counts(candidates),
        "root_count": len({item.root_example_id for item in candidates}),
        "ast_family_count": len({item.ast_family_id for item in candidates}),
        "candidate_id_unique": (
            len({item.candidate_id for item in candidates}) == len(candidates)
        ),
        "normalized_input_unique": (
            len({item.normalized_input for item in candidates}) == len(candidates)
        ),
        "review_status": {"pending": len(candidates)},
        "isolation": isolation,
        "outputs": {
            split: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for split, path in outputs.items()
        },
    }
    _write_new_json(audit_path, audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0


def _audit_command(args: argparse.Namespace) -> int:
    candidates: list[EvaluationCandidate] = []
    candidate_files = [Path(item) for item in args.candidates]
    for path in candidate_files:
        candidates.extend(load_candidate_jsonl(path))
    if not candidates:
        raise ValueError("candidate audit received no rows")
    global_values = {
        key: [item.boundary_values()[key] for item in candidates]
        for key in (
            "candidate_id",
            "normalized_input",
            "root_example_id",
            "ast_family_id",
        )
    }
    for key, values in global_values.items():
        if len(values) != len(set(values)):
            raise ValueError(f"candidate audit found duplicate {key}")
    split_rows = {
        split: [item for item in candidates if item.eval_split == split]
        for split in EVALUATION_SPLITS
    }
    if not all(split_rows.values()):
        raise ValueError("candidate audit requires all three evaluation splits")
    split_overlap: dict[str, dict[str, int]] = {}
    for left_index, left in enumerate(EVALUATION_SPLITS):
        for right in EVALUATION_SPLITS[left_index + 1 :]:
            shared: dict[str, int] = {}
            for key in (
                "candidate_id",
                "normalized_input",
                "root_example_id",
                "ast_family_id",
            ):
                count = len(
                    {item.boundary_values()[key] for item in split_rows[left]}
                    & {item.boundary_values()[key] for item in split_rows[right]}
                )
                if count:
                    shared[key] = count
            split_overlap[f"{left}|{right}"] = shared
    if any(split_overlap.values()):
        raise ValueError(f"evaluation splits overlap: {split_overlap}")

    manifests = [
        load_boundary_manifest(args.train_manifest),
        load_boundary_manifest(args.existing_dev_manifest),
        load_boundary_manifest(args.frozen_manifest),
    ]
    isolation = enforce_boundary_isolation(candidates, manifests)
    report = {
        "schema_version": "kotowake.eval-isolation-audit.v1",
        "candidate_count": len(candidates),
        "split_counts": {split: len(rows) for split, rows in split_rows.items()},
        "candidate_id_unique": True,
        "normalized_input_unique": True,
        "root_example_id_unique": True,
        "ast_family_id_unique": True,
        "root_count": len({item.root_example_id for item in candidates}),
        "ast_family_count": len({item.ast_family_id for item in candidates}),
        "split_overlap": split_overlap,
        "boundary_isolation": isolation,
        "candidate_files": {
            path.name: sha256_file(path) for path in candidate_files
        },
        "all_zero": True,
    }
    _write_new_json(Path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


def _v2_rows(candidates: Iterable[EvaluationCandidate]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: item.candidate_id):
        example = V2Example.from_jir(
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
        )
        rows.append(example.to_jsonable())
    return rows


def _write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    data = b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
    _write_new(path, data)


def _review_command(args: argparse.Namespace) -> int:
    candidates: list[EvaluationCandidate] = []
    for pending in args.pending:
        candidates.extend(load_candidate_jsonl(pending))
    response = json.loads(Path(args.response).read_text(encoding="utf-8"))
    reviewed = apply_review_response(candidates, response)
    approved = [item for item in reviewed if item.review_status == "approved"]
    rejected = [item for item in reviewed if item.review_status == "rejected"]

    output_dir = Path(args.output_directory)
    paths = {
        "calibration_candidates": output_dir / "calibration.approved.jsonl",
        "calibration_v2": output_dir / "calibration.v2.jsonl",
        "internal_candidates": output_dir / "internal_test.approved.jsonl",
        "internal_v2": output_dir / "internal_test.v2.jsonl",
        "blind_candidates": output_dir / "blind_frozen_v2.approved.jsonl",
        "rejected": output_dir / "rejected.jsonl",
        "audit": output_dir / "review-audit.json",
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"refusing to overwrite: {path}")

    by_split = {
        split: [item for item in approved if item.eval_split == split]
        for split in EVALUATION_SPLITS
    }
    dump_candidate_jsonl(by_split[CALIBRATION], paths["calibration_candidates"])
    _write_jsonl_new(paths["calibration_v2"], _v2_rows(by_split[CALIBRATION]))
    dump_candidate_jsonl(by_split[INTERNAL_TEST], paths["internal_candidates"])
    _write_jsonl_new(paths["internal_v2"], _v2_rows(by_split[INTERNAL_TEST]))
    dump_candidate_jsonl(by_split[BLIND_FROZEN_V2], paths["blind_candidates"])
    dump_candidate_jsonl(rejected, paths["rejected"])

    audit = {
        "schema_version": "kotowake.eval-review-audit.v1",
        "candidate_count": len(reviewed),
        "approved_by_split": {
            split: len(by_split[split]) for split in EVALUATION_SPLITS
        },
        "rejected": len(rejected),
        "reviewer": dict(response.get("reviewer", {})),
        "response_sha256": sha256_file(args.response),
        "outputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in paths.items()
            if name != "audit"
        },
    }
    _write_new_json(paths["audit"], audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0


def _capacity_command(args: argparse.Namespace) -> int:
    candidates = load_candidate_jsonl(args.internal_candidates)
    predictions: dict[str, str] = {}
    for candidate in candidates:
        try:
            predictions[candidate.candidate_id] = natural_to_jir(candidate.input)
        except Exception:
            predictions[candidate.candidate_id] = ""
    report = assess_internal_gate_capacity(candidates, predictions)
    _write_new_json(Path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["eligible"] else 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--input", nargs="+", required=True)
    manifest.add_argument("--role", choices=("train", "existing_dev", "frozen"), required=True)
    manifest.add_argument("--dataset-id", required=True)
    manifest.add_argument("--tier", default="")
    manifest.add_argument("--root-fallback", choices=("none", "id"), default="none")
    manifest.add_argument(
        "--verify-export",
        default="",
        help=(
            "active V2 JSONL whose ID/input/AST-family sets and record count must "
            "match the provenance-rich input rows"
        ),
    )
    manifest.add_argument("--output", required=True)
    manifest.set_defaults(func=_manifest_command)

    phase_a = subparsers.add_parser("import-phase-a-seal")
    phase_a.add_argument("--seal", required=True)
    phase_a.add_argument("--output", required=True)
    phase_a.set_defaults(func=_import_phase_a_command)

    draft = subparsers.add_parser("draft-spec")
    draft.add_argument("--output", required=True)
    draft.add_argument(
        "--kind",
        choices=(
            "current",
            "legacy-v1",
            "rule-safe-supplement",
            "residual-supplement",
        ),
        default="current",
    )
    draft.set_defaults(func=_draft_spec_command)

    build = subparsers.add_parser("build")
    build.add_argument("--spec", required=True)
    build.add_argument("--train-manifest", required=True)
    build.add_argument("--existing-dev-manifest", required=True)
    build.add_argument("--frozen-manifest", required=True)
    build.add_argument("--output-directory", required=True)
    build.set_defaults(func=_build_command)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--candidates", nargs="+", required=True)
    audit.add_argument("--train-manifest", required=True)
    audit.add_argument("--existing-dev-manifest", required=True)
    audit.add_argument("--frozen-manifest", required=True)
    audit.add_argument("--output", required=True)
    audit.set_defaults(func=_audit_command)

    review = subparsers.add_parser("review")
    review.add_argument("--pending", nargs="+", required=True)
    review.add_argument("--response", required=True)
    review.add_argument("--output-directory", required=True)
    review.set_defaults(func=_review_command)

    capacity = subparsers.add_parser("capacity")
    capacity.add_argument("--internal-candidates", required=True)
    capacity.add_argument("--output", required=True)
    capacity.set_defaults(func=_capacity_command)
    return parser


def main() -> int:
    args = _parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
