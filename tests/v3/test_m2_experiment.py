from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from kotowake.v3.representation import RepresentationArm, build_m2_corpus, evaluate_m2
from kotowake.v3.representation.evaluation import _measure_scores, _report_to_bytes


@pytest.fixture(scope="module")
def report():
    return evaluate_m2()


def test_fixed_corpus_counts_coverage_and_overlap() -> None:
    corpus = build_m2_corpus()
    all_cases = corpus.train + corpus.dev_eval
    train_constants = {binding.term for case in corpus.train for binding in case.atom.bindings}
    eval_constants = {binding.term for case in corpus.dev_eval for binding in case.atom.bindings}
    train_predicates = {case.atom.signature.id for case in corpus.train}
    eval_predicates = {case.atom.signature.id for case in corpus.dev_eval}

    assert len(all_cases) == 192
    assert len(corpus.train) == 128
    assert len(corpus.dev_eval) == 64
    assert set(corpus.train).isdisjoint(corpus.dev_eval)
    assert {case.atom for case in corpus.train}.isdisjoint(case.atom for case in corpus.dev_eval)
    assert len(train_constants) == len(eval_constants) == 64
    assert len(train_predicates) == len(eval_predicates) == 42
    assert tuple(case.case_index for case in corpus.train) == tuple(range(128))
    assert tuple(case.case_index for case in corpus.dev_eval) == tuple(range(128, 192))


def test_report_order_counts_and_tpr_hard_gates(report) -> None:
    assert report.schema_version == "v3-m2-metrics.1"
    assert tuple((metric.arm, metric.seed) for metric in report.metrics) == tuple(
        (arm, seed) for arm in (RepresentationArm.TPR, RepresentationArm.PHASE_VSA) for seed in (0, 1, 2)
    )
    for metric in report.metrics:
        assert metric.permutation_total == 151
        assert metric.permutation_bit_exact == 151
        assert metric.swap_total == 64
        assert metric.swap_changed == 64
        assert metric.predicate_query_count == 64
        assert metric.role_query_count == 292
        assert metric.serialization_roundtrip is True
        assert metric.subprocess_reproducible is True

    for metric in report.metrics[:3]:
        assert metric.arm is RepresentationArm.TPR
        assert metric.predicate_top1_correct == 64
        assert metric.role_top1_correct == 292
        assert metric.total_top1_accuracy == 1.0
        assert metric.mean_reciprocal_rank == 1.0
        assert metric.minimum_correct_margin == 1.0
        assert metric.mean_correct_similarity == 1.0
        assert metric.max_contraction_abs_error == 0.0

    for metric in report.metrics[3:]:
        assert metric.arm is RepresentationArm.PHASE_VSA
        assert metric.max_contraction_abs_error is None


def test_report_json_contract_is_canonical(report) -> None:
    data = _report_to_bytes(report)
    parsed = json.loads(data)
    root = Path(__file__).resolve().parents[2]

    assert parsed["schema_version"] == "v3-m2-metrics.1"
    assert parsed["corpus"] == {
        "canonical_atom_overlap": 0,
        "dev_eval_constant_coverage": 64,
        "dev_eval_count": 64,
        "dev_eval_predicate_coverage": 42,
        "train_constant_coverage": 64,
        "train_count": 128,
        "train_predicate_coverage": 42,
    }
    assert len(parsed["metrics"]) == 6
    assert parsed["metrics"][0]["arm"] == "tpr"
    assert parsed["metrics"][0]["total_top1_accuracy"] == float.hex(1.0)
    assert data == json.dumps(parsed, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    assert (root / "docs/v3/tasks/V3-M2-metrics.json").read_bytes() == data + b"\n"


def test_tied_correct_score_is_neither_top1_nor_mrr_order_break() -> None:
    measurement = _measure_scores((0.75, 0.75, 0.25), 0)

    assert measurement.top1_correct is False
    assert measurement.reciprocal_rank == 0.0
    assert measurement.margin == 0.0


@pytest.mark.parametrize("arm", ["tpr", "phase_vsa"])
@pytest.mark.parametrize("hash_seed", ["0", "999"])
def test_private_worker_emits_one_digest_line(arm: str, hash_seed: str) -> None:
    root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = hash_seed
    process = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_v3_m2.py",
            "--_worker-encoding",
            arm,
            "0",
            "128",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        check=False,
    )

    assert process.returncode == 0
    assert process.stderr == b""
    assert process.stdout.endswith(b"\n")
    digest = process.stdout[:-1]
    assert len(digest) == 64
    assert all(byte in b"0123456789abcdef" for byte in digest)


def test_new_source_stays_within_dependency_boundary() -> None:
    root = Path(__file__).resolve().parents[2]
    modules: set[str] = set()
    combined_source = ""
    for path in sorted((root / "src/kotowake/v3/representation").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        combined_source += source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module)

    forbidden_prefixes = (
        "kotowake.vector",
        "kotowake.v2",
        "numpy",
        "torch",
        "transformers",
        "kotowake.v3.core.factors",
        "kotowake.v3.core.inference",
        "kotowake.v3.core.results",
        "kotowake.v3.core.variables",
        "kotowake.v3.core.evidence",
    )
    assert not any(
        module == prefix or module.startswith(prefix + ".")
        for module in modules
        for prefix in forbidden_prefixes
    )
    assert "kotowake.v3.core" not in modules
    assert "kotowake.v3.core.types" in modules
    assert "expected_jir" not in combined_source
