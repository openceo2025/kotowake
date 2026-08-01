"""The consumed Phase-A frozen set stays immutable and cannot be remeasured."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "examples" / "v2_eval_phaseA.jsonl"
SEAL = ROOT / "docs" / "reports" / "v2-eval-phaseA-seal.json"


def load_seal() -> dict:
    return json.loads(SEAL.read_text(encoding="utf-8"))


def load_n5_module():
    path = ROOT / "scripts" / "n5_frozen_measurement.py"
    spec = importlib.util.spec_from_file_location("n5_frozen_measurement_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phaseA_frozen_bytes_match_consumed_seal():
    seal = load_seal()
    assert seal["state"] == "consumed"
    assert seal["record_count"] == 369
    assert hashlib.sha256(DATASET.read_bytes()).hexdigest() == seal["dataset_sha256"]


def test_phaseA_boundary_contains_no_plaintext_examples():
    seal = load_seal()
    boundary = seal["boundary"]
    assert set(boundary) == {
        "candidate_id",
        "normalized_input_sha256",
        "root_example_id",
        "ast_family_id",
    }
    assert len(boundary["candidate_id"]) == 369
    assert len(boundary["normalized_input_sha256"]) == 369
    assert all(len(value) == 64 for value in boundary["normalized_input_sha256"])


def test_historical_n5_script_refuses_second_measurement():
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "n5_frozen_measurement.py"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    assert completed.returncode == 2
    assert "already consumed" in completed.stderr


def test_historical_n5_fails_closed_when_canonical_seal_is_missing(
    tmp_path: Path, monkeypatch
):
    module = load_n5_module()
    monkeypatch.setattr(module, "CANONICAL_SEAL", tmp_path / "missing.json")

    assert "required canonical seal is missing" in module.sealed_measurement_error()
