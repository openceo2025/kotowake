"""Shared fixed-budget evaluation for the two V3-M2 representation arms."""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence

from kotowake.v3.core.types import Atom, Binding, ConstantRef

from .common import (
    M2Error,
    M2_SEEDS,
    EncodedAtom,
    RepresentationArm,
    RoleBindingEncoder,
    encoding_from_bytes,
    encoding_to_bytes,
    make_spec,
)
from .phase_vsa import PhaseVsaEncoder
from .synthetic import M2Corpus, SyntheticCase, build_m2_corpus
from .tpr import TensorProductEncoder


_METRICS_SCHEMA = "v3-m2-metrics.1"


@dataclass(frozen=True, slots=True)
class ArmMetrics:
    arm: RepresentationArm
    seed: int
    permutation_total: int
    permutation_bit_exact: int
    swap_total: int
    swap_changed: int
    predicate_query_count: int
    predicate_top1_correct: int
    role_query_count: int
    role_top1_correct: int
    total_top1_accuracy: float
    mean_reciprocal_rank: float
    minimum_correct_margin: float
    mean_correct_similarity: float
    max_contraction_abs_error: float | None
    serialization_roundtrip: bool
    subprocess_reproducible: bool

    def __post_init__(self) -> None:
        if not isinstance(self.arm, RepresentationArm):
            raise TypeError("arm must be RepresentationArm")
        integer_fields = (
            "seed",
            "permutation_total",
            "permutation_bit_exact",
            "swap_total",
            "swap_changed",
            "predicate_query_count",
            "predicate_top1_correct",
            "role_query_count",
            "role_top1_correct",
        )
        for name in integer_fields:
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be a built-in int")
        for name in (
            "total_top1_accuracy",
            "mean_reciprocal_rank",
            "minimum_correct_margin",
            "mean_correct_similarity",
        ):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite built-in float")
        if self.max_contraction_abs_error is not None and (
            type(self.max_contraction_abs_error) is not float
            or not math.isfinite(self.max_contraction_abs_error)
        ):
            raise ValueError("max_contraction_abs_error must be finite float or None")
        if type(self.serialization_roundtrip) is not bool or type(self.subprocess_reproducible) is not bool:
            raise TypeError("metric flags must be bool")


@dataclass(frozen=True, slots=True)
class M2Report:
    schema_version: str
    corpus: M2Corpus
    metrics: tuple[ArmMetrics, ...]

    def __post_init__(self) -> None:
        if self.schema_version != _METRICS_SCHEMA:
            raise ValueError("unknown M2 report schema")
        if not isinstance(self.corpus, M2Corpus):
            raise TypeError("corpus must be M2Corpus")
        if not isinstance(self.metrics, tuple) or any(
            not isinstance(metric, ArmMetrics) for metric in self.metrics
        ):
            raise TypeError("metrics must be a tuple of ArmMetrics")


@dataclass(frozen=True, slots=True)
class _QueryMeasurement:
    top1_correct: bool
    reciprocal_rank: float
    margin: float
    correct_similarity: float


def _measure_scores(scores: Sequence[float], correct_index: int) -> _QueryMeasurement:
    if not scores or not 0 <= correct_index < len(scores):
        raise M2Error("invalid recovery score set")
    if any(type(value) is not float or not math.isfinite(value) for value in scores):
        raise M2Error("recovery scores must be finite floats")
    correct = scores[correct_index]
    incorrect = [value for index, value in enumerate(scores) if index != correct_index]
    best_incorrect = max(incorrect)
    tied = any(value == correct for value in incorrect)
    top1 = correct > best_incorrect
    reciprocal_rank = 0.0 if tied else 1.0 / (1 + sum(value > correct for value in incorrect))
    return _QueryMeasurement(top1, reciprocal_rank, correct - best_incorrect, correct)


def _make_encoder(arm: RepresentationArm, seed: int, corpus: M2Corpus) -> RoleBindingEncoder:
    spec = make_spec(arm, seed, corpus.registry)
    if arm is RepresentationArm.TPR:
        return TensorProductEncoder(corpus.registry, spec)
    return PhaseVsaEncoder(corpus.registry, spec)


def _serialized_roundtrip(encoder: RoleBindingEncoder, cases: tuple[SyntheticCase, ...]) -> bool:
    for case in cases:
        encoded = encoder.encode_atom(case.atom)
        first = encoding_to_bytes(encoded)
        second = encoding_to_bytes(encoded)
        if first != second:
            return False
        decoded = encoding_from_bytes(first)
        if decoded != encoded or encoding_to_bytes(decoded) != first:
            return False
    return True


def _permutation_counts(
    encoder: RoleBindingEncoder,
    cases: tuple[SyntheticCase, ...],
) -> tuple[int, int]:
    total = 0
    exact = 0
    for case in cases:
        atom = case.atom
        base = encoding_to_bytes(encoder.encode_atom(atom))
        reversed_atom = Atom(atom.signature, tuple(reversed(atom.bindings)))
        rotated_bindings = atom.bindings[1:] + atom.bindings[:1]
        rotated_atom = Atom(atom.signature, rotated_bindings)
        for variant in (reversed_atom, rotated_atom):
            total += 1
            exact += encoding_to_bytes(encoder.encode_atom(variant)) == base

    arity_four = next(case for case in cases if case.case_index == 128)
    base_bindings = arity_four.atom.bindings
    base = encoding_to_bytes(encoder.encode_atom(arity_four.atom))
    for permutation in itertools.permutations(base_bindings):
        if permutation == base_bindings:
            continue
        total += 1
        variant = Atom(arity_four.atom.signature, permutation)
        exact += encoding_to_bytes(encoder.encode_atom(variant)) == base
    return total, exact


def _swap_counts(
    encoder: RoleBindingEncoder,
    cases: tuple[SyntheticCase, ...],
) -> tuple[int, int]:
    changed = 0
    for case in cases:
        atom = case.atom
        first = atom.bindings[0]
        second = atom.bindings[1]
        if first.term == second.term:
            raise M2Error("fixed r0/r1 swap requires distinct fillers")
        swapped_bindings = list(atom.bindings)
        swapped_bindings[0] = Binding(first.role, second.term)
        swapped_bindings[1] = Binding(second.role, first.term)
        swapped = Atom(atom.signature, tuple(swapped_bindings))
        changed += encoding_to_bytes(encoder.encode_atom(swapped)) != encoding_to_bytes(
            encoder.encode_atom(atom)
        )
    return len(cases), changed


def _recovery_measurements(
    encoder: RoleBindingEncoder,
    corpus: M2Corpus,
) -> tuple[int, int, int, int, list[_QueryMeasurement], float | None]:
    predicate_correct = 0
    role_correct = 0
    predicate_count = 0
    role_count = 0
    measurements: list[_QueryMeasurement] = []
    contraction_error = 0.0 if isinstance(encoder, TensorProductEncoder) else None

    for case in corpus.dev_eval:
        encoded = encoder.encode_atom(case.atom)
        predicate_scores = tuple(
            encoder.score_predicate(encoded, candidate)
            for candidate in corpus.registry.predicate_ids
        )
        predicate_index = corpus.registry.predicate_ids.index(case.atom.signature.id)
        predicate_measurement = _measure_scores(predicate_scores, predicate_index)
        predicate_count += 1
        predicate_correct += predicate_measurement.top1_correct
        measurements.append(predicate_measurement)
        if isinstance(encoder, TensorProductEncoder):
            expected = encoder.predicate_vector(case.atom.signature.id)
            recovered = encoder.contract_predicate(encoded)
            contraction_error = max(
                contraction_error or 0.0,
                max(abs(actual - target) for actual, target in zip(recovered, expected)),
            )

        for binding in case.atom.bindings:
            if not isinstance(binding.term, ConstantRef):
                raise M2Error("fixed corpus unexpectedly contains a non-constant term")
            role_scores = tuple(
                encoder.score_role(encoded, binding.role, candidate)
                for candidate in corpus.registry.constants
            )
            role_index = corpus.registry.constants.index(binding.term)
            role_measurement = _measure_scores(role_scores, role_index)
            role_count += 1
            role_correct += role_measurement.top1_correct
            measurements.append(role_measurement)
            if isinstance(encoder, TensorProductEncoder):
                expected = encoder.term_vector(binding.term)
                recovered = encoder.contract_role(encoded, binding.role)
                contraction_error = max(
                    contraction_error or 0.0,
                    max(abs(actual - target) for actual, target in zip(recovered, expected)),
                )
    return (
        predicate_count,
        predicate_correct,
        role_count,
        role_correct,
        measurements,
        contraction_error,
    )


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _worker_output(arm: RepresentationArm, seed: int, hash_seed: str) -> tuple[int, bytes, bytes]:
    root = _repository_root()
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = hash_seed
    source_path = str(root / "src")
    current_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = source_path if not current_path else source_path + os.pathsep + current_path
    process = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_v3_m2.py",
            "--_worker-encoding",
            arm.value,
            str(seed),
            "128",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        check=False,
    )
    return process.returncode, process.stdout, process.stderr


def _subprocess_reproducible(arm: RepresentationArm, seed: int) -> bool:
    first = _worker_output(arm, seed, "0")
    second = _worker_output(arm, seed, "999")
    return (
        first[0] == 0
        and second[0] == 0
        and first[2] == b""
        and second[2] == b""
        and first[1] == second[1]
        and len(first[1]) == 65
        and first[1].endswith(b"\n")
    )


def _evaluate_arm(arm: RepresentationArm, seed: int, corpus: M2Corpus) -> ArmMetrics:
    encoder = _make_encoder(arm, seed, corpus)
    permutation_total, permutation_exact = _permutation_counts(encoder, corpus.dev_eval)
    swap_total, swap_changed = _swap_counts(encoder, corpus.dev_eval)
    (
        predicate_count,
        predicate_correct,
        role_count,
        role_correct,
        measurements,
        contraction_error,
    ) = _recovery_measurements(encoder, corpus)
    total_queries = predicate_count + role_count
    return ArmMetrics(
        arm=arm,
        seed=seed,
        permutation_total=permutation_total,
        permutation_bit_exact=permutation_exact,
        swap_total=swap_total,
        swap_changed=swap_changed,
        predicate_query_count=predicate_count,
        predicate_top1_correct=predicate_correct,
        role_query_count=role_count,
        role_top1_correct=role_correct,
        total_top1_accuracy=float((predicate_correct + role_correct) / total_queries),
        mean_reciprocal_rank=float(math.fsum(item.reciprocal_rank for item in measurements) / total_queries),
        minimum_correct_margin=float(min(item.margin for item in measurements)),
        mean_correct_similarity=float(
            math.fsum(item.correct_similarity for item in measurements) / total_queries
        ),
        max_contraction_abs_error=(
            None if contraction_error is None else float(contraction_error)
        ),
        serialization_roundtrip=_serialized_roundtrip(encoder, corpus.dev_eval),
        subprocess_reproducible=_subprocess_reproducible(arm, seed),
    )


def _assert_tpr_hard_gates(metrics: tuple[ArmMetrics, ...]) -> None:
    for metric in metrics:
        if metric.arm is not RepresentationArm.TPR:
            continue
        if not (
            metric.permutation_total == metric.permutation_bit_exact == 151
            and metric.swap_total == metric.swap_changed == 64
            and metric.predicate_query_count == metric.predicate_top1_correct == 64
            and metric.role_query_count == metric.role_top1_correct == 292
            and metric.total_top1_accuracy == 1.0
            and metric.minimum_correct_margin == 1.0
            and metric.max_contraction_abs_error == 0.0
            and metric.serialization_roundtrip
            and metric.subprocess_reproducible
        ):
            raise M2Error(f"TPR hard gate failed at seed {metric.seed}")


def _assert_seed_changes_payload(corpus: M2Corpus) -> None:
    case = next(case for case in corpus.dev_eval if case.case_index == 128)
    for arm in (RepresentationArm.TPR, RepresentationArm.PHASE_VSA):
        first = _make_encoder(arm, 0, corpus).encode_atom(case.atom)
        second = _make_encoder(arm, 1, corpus).encode_atom(case.atom)
        if encoding_to_bytes(first) == encoding_to_bytes(second):
            raise M2Error(f"{arm.value} seed 0 and 1 payloads must differ")


def evaluate_m2() -> M2Report:
    corpus = build_m2_corpus()
    metrics = tuple(
        _evaluate_arm(arm, seed, corpus)
        for arm in (RepresentationArm.TPR, RepresentationArm.PHASE_VSA)
        for seed in M2_SEEDS
    )
    _assert_tpr_hard_gates(metrics)
    _assert_seed_changes_payload(corpus)
    return M2Report(_METRICS_SCHEMA, corpus, metrics)


def _coverage(cases: tuple[SyntheticCase, ...]) -> tuple[int, int]:
    constants = {binding.term for case in cases for binding in case.atom.bindings}
    predicates = {case.atom.signature.id for case in cases}
    return len(constants), len(predicates)


def _metric_document(metric: ArmMetrics) -> dict[str, object]:
    result: dict[str, object] = {}
    for field in fields(metric):
        value = getattr(metric, field.name)
        if isinstance(value, RepresentationArm):
            result[field.name] = value.value
        elif type(value) is float:
            result[field.name] = value.hex()
        else:
            result[field.name] = value
    return result


def _report_to_bytes(report: M2Report) -> bytes:
    if not isinstance(report, M2Report):
        raise TypeError("report must be M2Report")
    train_constants, train_predicates = _coverage(report.corpus.train)
    eval_constants, eval_predicates = _coverage(report.corpus.dev_eval)
    overlap = len(
        {case.atom for case in report.corpus.train}.intersection(
            case.atom for case in report.corpus.dev_eval
        )
    )
    document = {
        "schema_version": report.schema_version,
        "corpus": {
            "train_count": len(report.corpus.train),
            "dev_eval_count": len(report.corpus.dev_eval),
            "canonical_atom_overlap": overlap,
            "train_constant_coverage": train_constants,
            "dev_eval_constant_coverage": eval_constants,
            "train_predicate_coverage": train_predicates,
            "dev_eval_predicate_coverage": eval_predicates,
        },
        "metrics": [_metric_document(metric) for metric in report.metrics],
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _worker_encoding_digest(arm: RepresentationArm, seed: int, case_index: int) -> str:
    corpus = build_m2_corpus()
    case = next((item for item in corpus.dev_eval if item.case_index == case_index), None)
    if case is None:
        raise M2Error("worker case_index must identify a dev_eval case")
    encoder = _make_encoder(arm, seed, corpus)
    return hashlib.sha256(encoding_to_bytes(encoder.encode_atom(case.atom))).hexdigest()


__all__ = ["ArmMetrics", "M2Report", "evaluate_m2"]
