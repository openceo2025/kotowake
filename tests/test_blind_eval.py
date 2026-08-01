"""Blind-v2 encryption, commitment, and one-run receipt tests."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import kotowake.v2.blind_eval as blind_eval_module

from kotowake.v2.blind_eval import (
    FORBIDDEN_AUTHORITATIVE_SOURCE_DATASETS,
    LEGACY_BLIND_PACKAGE_VERSIONS,
    generate_passphrase_file,
    load_blind_manifest,
    read_passphrase_file,
    score_predictions_once,
    seal_blind_package,
)
from kotowake.v2.public_eval_seeds import build_public_authoring_spec_v1
from kotowake.v2.eval_boundaries import (
    BLIND_FROZEN_V2,
    AUTHORING_SPEC_VERSION,
    CALIBRATION,
    INTERNAL_TEST,
    REVIEW_RESPONSE_VERSION,
    apply_review_response,
    build_boundary_manifest,
    canonical_json_bytes,
    candidates_from_spec,
    load_boundary_manifest,
)
from kotowake.v2.eval_materialize import materialize_evaluation_sets

pytestmark = pytest.mark.skipif(
    shutil.which("openssl") is None,
    reason="OpenSSL is required for blind-v2 package tests",
)


PASSPHRASE = "unit-test-passphrase-with-more-than-sixteen-characters"


def _candidate(
    index: int = 1,
    split: str = BLIND_FROZEN_V2,
    *,
    source_dataset: str = "custodian-independent-blind-unit",
):
    spec = {
        "schema_version": AUTHORING_SPEC_VERSION,
        "spec_id": source_dataset,
        "revision": "2026-08-01",
        "authoring_actor_id": "agent:author",
        "authoring_session_id": f"session:author:{index}",
        "source_documents": ["docs/jir-format.md"],
        "cases": [
            {
                "source_example_id": f"blind-case-{index}",
                "root_key": f"blind-root-{index}",
                "input": f"担当者{index}が箱{index}を保管した。保管したか。",
                "target_jir": (
                    f"事実 F1: 保管する(主体=担当者{index}, 対象=箱{index}) = 真\n"
                    f"質問 Q1: 保管する(主体=担当者{index}, 対象=箱{index}) = ?"
                ),
                "capability": "L0",
                "spec_reference": "docs/jir-format.md#文",
            }
        ],
    }
    pending = replace(candidates_from_spec(spec)[0], eval_split=split)
    response = {
        "schema_version": REVIEW_RESPONSE_VERSION,
        "reviewer": {
            "review_method": "independent model review",
            "review_actor_id": "model:reviewer",
            "review_session_id": f"session:reviewer:{index}",
            "independence_basis": "different model and session",
        },
        "verdicts": [
            {
                "candidate_id": pending.candidate_id,
                "verdict": "ACCEPT",
                "confidence": 0.99,
                "reason": "",
            }
        ],
    }
    return apply_review_response([pending], response)[0]


def _manifests():
    root = Path(__file__).resolve().parents[1]
    boundary_dir = root / "docs" / "evaluation" / "v2-boundaries"
    return [
        load_boundary_manifest(boundary_dir / "train-active-v3.boundary.json"),
        load_boundary_manifest(
            boundary_dir / "existing-dev-active-v4.boundary.json"
        ),
        load_boundary_manifest(boundary_dir / "frozen-phaseA.boundary.json"),
    ]


def _write_candidates(path: Path, candidates) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"".join(
            canonical_json_bytes(candidate.to_jsonable()) + b"\n"
            for candidate in candidates
        )
    )


def _custody_evidence(tmp_path, *, blind_candidates=None, manifests=None):
    boundaries = list(manifests or _manifests())
    calibration = tmp_path / "custody" / "calibration.jsonl"
    internal = tmp_path / "custody" / "internal.jsonl"
    blind = tmp_path / "custody" / "blind.jsonl"
    selected_blind = list(blind_candidates or [_candidate()])
    _write_candidates(calibration, [_candidate(100, CALIBRATION)])
    _write_candidates(internal, [_candidate(200, INTERNAL_TEST)])
    _write_candidates(blind, selected_blind)
    materialized = materialize_evaluation_sets(
        calibration_sources=[calibration],
        internal_sources=[internal],
        blind_sources=[blind],
        boundary_manifests=boundaries,
        output_directory=tmp_path / "materialized",
        dataset_id="blind-unit-materialization",
    )
    return selected_blind, blind, materialized.audit, boundaries


def _sealed(tmp_path):
    candidates, blind_path, audit_path, manifests = _custody_evidence(tmp_path)
    paths = seal_blind_package(
        reviewed_source_paths=[blind_path],
        materialization_audit_path=audit_path,
        boundary_manifests=manifests,
        passphrase=PASSPHRASE,
        output_directory=tmp_path / "package",
        package_label="blind-v2-unit",
    )
    return candidates[0], paths


def _prediction_file(tmp_path, candidate, predicted_jir=None):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps(
            {
                "id": candidate.candidate_id,
                "predicted_jir": predicted_jir or candidate.gold_jir,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return predictions


def _rewrite_unkeyed_manifest_commitment(path: Path, mutation) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    mutation(value)
    unsigned = dict(value)
    unsigned.pop("manifest_sha256", None)
    unsigned.pop("manifest_hmac_sha256", None)
    value["manifest_sha256"] = "sha256:" + hashlib.sha256(
        canonical_json_bytes(unsigned)
    ).hexdigest()
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def test_seal_contains_public_input_but_no_plaintext_gold(tmp_path):
    candidate, paths = _sealed(tmp_path)
    public = paths.public_inputs.read_text(encoding="utf-8")
    public_row = json.loads(public)
    ciphertext = paths.sealed_gold.read_bytes()
    manifest_text = paths.manifest.read_text(encoding="utf-8")
    assert candidate.input in public
    assert candidate.gold_jir not in public
    assert set(public_row) == {"schema_version", "package_id", "id", "input"}
    assert {
        "gold_jir",
        "target_jir",
        "answer",
        "capability",
        "root_example_id",
        "ast_family_id",
        "spec_reference",
    }.isdisjoint(public_row)
    assert candidate.gold_jir.encode("utf-8") not in ciphertext
    assert candidate.gold_jir not in manifest_text
    manifest = load_blind_manifest(paths.manifest)
    assert manifest["record_count"] == 1
    assert manifest["key_custody_policy"].startswith("external_")
    assert manifest["authority_status"] == "custodian_attested_external_custody"
    assert manifest["custody_security_model"] == (
        "operational_same_host_not_os_isolated"
    )
    assert len(manifest["manifest_hmac_sha256"]) == 64
    assert manifest["active_boundary_policy"]["policy_version"].startswith(
        "kotowake.authoritative-blind-boundaries."
    )
    assert manifest["tracked_generator_isolation"]["all_zero"] is True
    assert manifest["tracked_generator_isolation"]["overlap"] == {
        "candidate_id": 0,
        "normalized_input": 0,
        "root_example_id": 0,
        "ast_family_id": 0,
    }
    assert manifest["materialization_audit"]["audit_sha256"].startswith(
        "sha256:"
    )
    assert manifest["materialization_audit"]["blind_record_count"] == 1
    assert manifest["materialization_audit"][
        "blind_reviewed_source_sha256"
    ] == manifest["reviewed_source_sha256"]
    assert manifest["provenance_gate"] == {
        "policy": "kotowake.authoritative-blind-provenance-denylist.v1",
        "tracked_generator_provenance_present": False,
    }


def test_pending_or_internal_candidate_cannot_be_sealed(tmp_path):
    _, blind_path, audit_path, manifests = _custody_evidence(tmp_path)
    candidate = _candidate()
    pending = replace(candidate, review_status="pending", corpus_tier="quarantine")
    _write_candidates(blind_path, [pending])
    with pytest.raises(ValueError, match="independent approval"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "pending",
            package_label="pending",
        )
    internal = replace(candidate, eval_split="internal_test")
    _write_candidates(blind_path, [internal])
    with pytest.raises(ValueError, match="non-blind-frozen"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "internal",
            package_label="internal",
        )


def test_blind_seal_rejects_duplicate_candidate_axes(tmp_path):
    _, blind_path, audit_path, manifests = _custody_evidence(tmp_path)
    candidate = _candidate()
    _write_candidates(blind_path, [candidate, candidate])
    with pytest.raises(ValueError, match="duplicate candidate_id"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "duplicates",
            package_label="duplicates",
        )


def test_blind_seal_rejects_boundaries_outside_active_policy(tmp_path):
    candidate = _candidate()
    _, blind_path, audit_path, _ = _custody_evidence(tmp_path)
    manifests = []
    for index, role in enumerate(("train", "existing_dev", "frozen"), start=1):
        row = (
            candidate.to_jsonable()
            if role == "train"
            else {
                "candidate_id": f"old-{index}",
                "input": f"既存入力{index}",
                "root_example_id": f"old-root-{index}",
                "ast_family_id": f"fam-old-{index}",
            }
        )
        manifests.append(
            build_boundary_manifest(
                [row],
                role=role,
                dataset_id=f"dataset-{role}",
                source_sha256=str(index) * 64,
            )
        )
    with pytest.raises(ValueError, match="active authoritative policy"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "overlap",
            package_label="overlap",
        )


def test_legacy_candidate_object_call_is_explicitly_non_authoritative(tmp_path):
    with pytest.raises(ValueError, match="legacy candidate-object.*non-authoritative"):
        seal_blind_package(
            [_candidate()],
            boundary_manifests=_manifests(),
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "legacy",
            package_label="legacy",
        )


def test_revoked_v1_package_label_cannot_be_reused(tmp_path):
    _, blind_path, audit_path, manifests = _custody_evidence(tmp_path)
    with pytest.raises(ValueError, match="revoked legacy blind package label"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "reused-label",
            package_label="kotowake-blind-v2-20260801-v1",
        )


def test_package_label_cannot_escape_output_directory(tmp_path):
    with pytest.raises(ValueError, match="package_label must be a basename slug"):
        seal_blind_package(
            reviewed_source_paths=[],
            materialization_audit_path=None,
            boundary_manifests=_manifests(),
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "package",
            package_label="../escape",
        )
    assert not (tmp_path / "escape.public.jsonl").exists()


def test_direct_api_rejects_repository_local_plaintext_even_if_ignored(tmp_path):
    _, _, audit_path, manifests = _custody_evidence(tmp_path)
    # The module cannot query Git state and deliberately does not need to: any
    # resolved path under the checkout is rejected, tracked or ignored.
    repository_plaintext = Path(__file__).resolve()
    with pytest.raises(ValueError, match="outside the repository"):
        seal_blind_package(
            reviewed_source_paths=[repository_plaintext],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "in-repo",
            package_label="in-repo",
        )


def test_cli_rejects_repository_local_plaintext_before_loading_it(tmp_path):
    _, _, audit_path, _ = _custody_evidence(tmp_path)
    key_path = tmp_path / "external.key"
    generate_passphrase_file(key_path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "blind_v2.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "seal",
            "--candidates",
            str(Path(__file__).resolve()),
            "--train-manifest",
            str(tmp_path / "unused-train.json"),
            "--existing-dev-manifest",
            str(tmp_path / "unused-dev.json"),
            "--frozen-manifest",
            str(tmp_path / "unused-frozen.json"),
            "--materialization-audit",
            str(audit_path),
            "--key-file",
            str(key_path),
            "--output-directory",
            str(tmp_path / "cli-output"),
            "--package-label",
            "cli-in-repo",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "outside the repository" in result.stderr
    assert not (tmp_path / "cli-output").exists()


def test_cli_run_once_has_no_receipt_directory_override(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "blind_v2.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "run-once",
            "--public-inputs",
            "unused-public",
            "--sealed-gold",
            "unused-gold",
            "--manifest",
            "unused-manifest",
            "--predictions",
            "unused-predictions",
            "--key-file",
            "unused-key",
            "--receipt-directory",
            str(tmp_path / "bypass"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unrecognized arguments: --receipt-directory" in result.stderr


def test_public_custody_auditor_has_no_receipt_directory_override(tmp_path):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "audit_blind_v2_custody.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--public-inputs",
            "unused-public",
            "--sealed-gold",
            "unused-gold",
            "--manifest",
            "unused-manifest",
            "--materialization-audit",
            "unused-audit",
            "--reviewed-source",
            "unused-source",
            "--output",
            str(tmp_path / "unused-output"),
            "--receipt-directory",
            str(tmp_path / "bypass"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unrecognized arguments: --receipt-directory" in result.stderr


def test_blind_seal_requires_exact_self_hashed_materialization_audit(tmp_path):
    _, blind_path, audit_path, manifests = _custody_evidence(tmp_path)
    _write_candidates(blind_path, [_candidate(2)])
    with pytest.raises(ValueError, match="reviewed-source hash mismatch"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "mismatch",
            package_label="mismatch",
        )

    tampered = json.loads(audit_path.read_text(encoding="utf-8"))
    tampered["blind_custody_commitment"]["record_count"] += 1
    audit_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="commitment mismatch"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "tampered-audit",
            package_label="tampered-audit",
        )


@pytest.mark.parametrize(
    "source_dataset",
    sorted(FORBIDDEN_AUTHORITATIVE_SOURCE_DATASETS),
)
def test_tracked_generator_source_datasets_are_forbidden(
    tmp_path, source_dataset
):
    candidate = _candidate(source_dataset=source_dataset)
    _, blind_path, audit_path, manifests = _custody_evidence(
        tmp_path,
        blind_candidates=[candidate],
    )
    with pytest.raises(ValueError, match="tracked-generator provenance is forbidden"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "forbidden",
            package_label="forbidden",
        )


def test_tracked_generator_actor_cannot_bypass_by_renaming_source(tmp_path):
    candidate = replace(
        _candidate(source_dataset="renamed-external-source"),
        authoring_actor_id="automation:public-spec-expander-v1",
    )
    _, blind_path, audit_path, manifests = _custody_evidence(
        tmp_path,
        blind_candidates=[candidate],
    )
    with pytest.raises(ValueError, match="authoring_actor_id"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "renamed",
            package_label="renamed",
        )


def test_forged_ast_family_and_mechanical_checks_cannot_hide_tracked_gold(tmp_path):
    tracked = candidates_from_spec(build_public_authoring_spec_v1())[0]
    forged = replace(
        _candidate(source_dataset="custodian-renamed-tracked-copy"),
        candidate_id="external-forged-candidate",
        root_example_id="external-forged-root",
        ast_family_id="fam-forged-family",
        input=tracked.input,
        gold_jir=tracked.gold_jir,
        mechanical_checks={"ok": True, "failures": []},
    )
    _, blind_path, audit_path, manifests = _custody_evidence(
        tmp_path / "forged",
        blind_candidates=[forged],
    )
    with pytest.raises(ValueError, match="ast_family_id_mismatch"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "forged-package",
            package_label="forged",
        )


def test_in_sealer_four_axis_gate_rejects_renamed_tracked_candidate(tmp_path):
    tracked = candidates_from_spec(build_public_authoring_spec_v1())[0]
    renamed = replace(
        _candidate(source_dataset="custodian-renamed-tracked-copy"),
        candidate_id=tracked.candidate_id,
        root_example_id=tracked.root_example_id,
        ast_family_id=tracked.ast_family_id,
        input=tracked.input,
        gold_jir=tracked.gold_jir,
        mechanical_checks={"ok": True, "failures": []},
    )
    _, blind_path, audit_path, manifests = _custody_evidence(
        tmp_path / "tracked-overlap",
        blind_candidates=[renamed],
    )
    with pytest.raises(ValueError, match="four-axis gate"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "tracked-overlap-package",
            package_label="tracked-overlap",
        )


def test_malformed_gold_is_reparsed_despite_claimed_mechanical_ok(tmp_path):
    malformed = replace(
        _candidate(source_dataset="custodian-malformed"),
        gold_jir="これは有効なJIRではない",
        ast_family_id="fam-forged-family",
        mechanical_checks={"ok": True, "failures": []},
    )
    _, blind_path, audit_path, manifests = _custody_evidence(
        tmp_path / "malformed",
        blind_candidates=[malformed],
    )
    with pytest.raises(ValueError, match="gold_parse_error"):
        seal_blind_package(
            reviewed_source_paths=[blind_path],
            materialization_audit_path=audit_path,
            boundary_manifests=manifests,
            passphrase=PASSPHRASE,
            output_directory=tmp_path / "malformed-package",
            package_label="malformed",
        )


@pytest.mark.parametrize("legacy_version", sorted(LEGACY_BLIND_PACKAGE_VERSIONS))
def test_legacy_manifests_are_rejected_as_non_authoritative(
    tmp_path, legacy_version
):
    legacy = tmp_path / "legacy.manifest.json"
    legacy.write_text(
        json.dumps({"schema_version": legacy_version}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="legacy blind-v2 package.*non-authoritative"):
        load_blind_manifest(legacy)


def test_aggregate_run_creates_receipt_and_second_run_is_refused(tmp_path):
    candidate, paths = _sealed(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps(
            {"id": candidate.candidate_id, "predicted_jir": candidate.gold_jir},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    receipt_dir = tmp_path / "receipts"
    report = score_predictions_once(
        public_inputs_path=paths.public_inputs,
        sealed_gold_path=paths.sealed_gold,
        manifest_path=paths.manifest,
        predictions_path=predictions,
        receipt_directory=receipt_dir,
        passphrase=PASSPHRASE,
    )
    assert report["total"] == 1
    assert report["content_match"] == 1
    assert "id" not in report
    receipt = next(receipt_dir.iterdir())
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert receipt_payload["status"] == "complete"
    assert receipt_payload["aggregate_report"] == report

    with pytest.raises(FileExistsError):
        score_predictions_once(
            public_inputs_path=paths.public_inputs,
            sealed_gold_path=paths.sealed_gold,
            manifest_path=paths.manifest,
            predictions_path=predictions,
            receipt_directory=receipt_dir,
            passphrase=PASSPHRASE,
        )


def test_scoring_uses_frozen_generator_policy_not_mutable_generators(
    tmp_path, monkeypatch
):
    candidate, paths = _sealed(tmp_path)
    predictions = _prediction_file(tmp_path, candidate)

    def generator_code_must_not_run():
        raise AssertionError("mutable generator code ran while scoring")

    monkeypatch.setattr(
        blind_eval_module,
        "_tracked_generator_reference",
        generator_code_must_not_run,
    )
    report = score_predictions_once(
        public_inputs_path=paths.public_inputs,
        sealed_gold_path=paths.sealed_gold,
        manifest_path=paths.manifest,
        predictions_path=predictions,
        receipt_directory=tmp_path / "frozen-policy-receipts",
        passphrase=PASSPHRASE,
    )
    assert report["content_match"] == 1


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("package_id", "blindv2-tampered-package"),
        ("one_run_receipt_name", "tampered.receipt.json"),
    ],
)
def test_keyed_manifest_rejects_control_field_tamper_before_receipt(
    tmp_path, field, replacement
):
    candidate, paths = _sealed(tmp_path)
    predictions = _prediction_file(tmp_path, candidate)
    _rewrite_unkeyed_manifest_commitment(
        paths.manifest,
        lambda value: value.__setitem__(field, replacement),
    )
    # The attacker can recompute the public SHA-256 structure check.
    load_blind_manifest(paths.manifest)
    receipt_dir = tmp_path / "tamper-receipts"
    with pytest.raises(ValueError, match="manifest HMAC authentication failed"):
        score_predictions_once(
            public_inputs_path=paths.public_inputs,
            sealed_gold_path=paths.sealed_gold,
            manifest_path=paths.manifest,
            predictions_path=predictions,
            receipt_directory=receipt_dir,
            passphrase=PASSPHRASE,
        )
    assert not receipt_dir.exists()


def test_wrong_passphrase_does_not_consume_receipt(tmp_path):
    candidate, paths = _sealed(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps({"id": candidate.candidate_id, "predicted_jir": "invalid"}) + "\n",
        encoding="utf-8",
    )
    receipt_dir = tmp_path / "receipts"
    with pytest.raises(ValueError, match="manifest HMAC authentication failed"):
        score_predictions_once(
            public_inputs_path=paths.public_inputs,
            sealed_gold_path=paths.sealed_gold,
            manifest_path=paths.manifest,
            predictions_path=predictions,
            receipt_directory=receipt_dir,
            passphrase="wrong-passphrase-that-is-still-long-enough",
        )
    assert not receipt_dir.exists()


def test_tampered_ciphertext_is_rejected_before_receipt(tmp_path):
    candidate, paths = _sealed(tmp_path)
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps({"id": candidate.candidate_id, "predicted_jir": "invalid"}) + "\n",
        encoding="utf-8",
    )
    data = bytearray(paths.sealed_gold.read_bytes())
    data[-1] ^= 1
    paths.sealed_gold.write_bytes(data)
    receipt_dir = tmp_path / "receipts"
    with pytest.raises(ValueError, match="sealed gold hash mismatch"):
        score_predictions_once(
            public_inputs_path=paths.public_inputs,
            sealed_gold_path=paths.sealed_gold,
            manifest_path=paths.manifest,
            predictions_path=predictions,
            receipt_directory=receipt_dir,
            passphrase=PASSPHRASE,
        )
    assert not receipt_dir.exists()


def test_key_file_is_exclusive_and_value_is_not_returned(tmp_path):
    key_path = tmp_path / "blind.key"
    returned = generate_passphrase_file(key_path)
    assert returned == key_path
    assert len(read_passphrase_file(key_path)) >= 16
    with pytest.raises(FileExistsError):
        generate_passphrase_file(key_path)


def test_direct_key_api_rejects_repository_path_without_creating_file():
    repository_key = (
        Path(__file__).resolve().parents[1] / "never-create-blind-unit.key"
    )
    assert not repository_key.exists()
    with pytest.raises(ValueError, match="key file must be outside the repository"):
        generate_passphrase_file(repository_key)
    assert not repository_key.exists()
