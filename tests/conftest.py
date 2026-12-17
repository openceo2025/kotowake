"""Skip tests whose inputs are absent from this checkout.

The public repository leaves out held-out evaluation data (blind, internal,
holdout and frozen sets), the generated ``data/`` tree and a few files that
copy those sets. Tests that read them are skipped there with the missing path
as the reason. In a checkout that has the files, nothing here skips anything.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# test file (or node id prefix) -> files it needs that may be withheld
NEEDS: dict[str, tuple[str, ...]] = {
    "tests/test_eval_policy.py::TestTheRealArtifactsSatisfyTheirPolicy::test_calibration_passes": (
        "examples/evaluation_v2/20260801-v2/materialization-audit.json",
    ),
    "tests/test_eval_policy.py::TestUpdatingAnArtifactRequiresAPolicyChange"
    "::test_the_pinned_commitments_match_the_current_artifacts": (
        "examples/evaluation_v2/20260801-v2/materialization-audit.json",
        "examples/role_corpus_v2_selector_holdout.jsonl",
    ),
    "tests/test_fld_manifest.py": ("data/benchmarks/jfld/manifest.json",),
    "tests/test_fld_materialize.py": ("data/benchmarks/jfld/manifest.json",),
    "tests/test_fld_parquet_export.py": ("data/benchmarks/jfld/manifest.json",),
    "tests/test_frozen_seal.py::test_phaseA_frozen_bytes_match_consumed_seal": ("examples/v2_eval_phaseA.jsonl",),
    "tests/test_p4_105_m2.py::test_candidate_dev_has_independent_review_and_full_oracle_reachability": (
        "examples/quarantine/role_candidate_dev_v1.jsonl",
    ),
    "tests/test_p4_105_m2.py::test_quarantine_is_not_promoted_in_place": (
        "examples/quarantine/role_candidate_dev_v1.jsonl",
    ),
    "tests/test_p4_106_107_role_milestone.py": ("examples/role_corpus_v2_selector_holdout.jsonl",),
    "tests/test_p4_108_internal_release.py": (
        "examples/evaluation_v2/fresh-internal-v2/internal_test.manifest.json",
    ),
    "tests/test_p4_110_blind_v4.py::test_blind_v4_contract_and_public_surface": ("examples/blind_v4",),
    "tests/v3/test_r2_data.py::test_sealed_checked_in_data_matches_drafts": ("data/v3/r2/v2/manifest.json",),
    "tests/v3/test_r2_data.py::test_resource_preflight_bound_to_actual_contract": (
        "data/v3/r2/resource-probe-v2.json",
    ),
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    missing = {key: [p for p in paths if not (ROOT / p).exists()] for key, paths in NEEDS.items()}
    missing = {key: paths for key, paths in missing.items() if paths}
    if not missing:
        return
    for item in items:
        node = item.nodeid
        for key, paths in missing.items():
            if node == key or node.startswith(key + "::") or node.startswith(key + "["):
                item.add_marker(pytest.mark.skip(reason="needs " + ", ".join(paths) + " (not in this checkout)"))
                break
