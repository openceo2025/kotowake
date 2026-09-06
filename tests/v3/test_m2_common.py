from __future__ import annotations

import hashlib
import json
import math
from dataclasses import FrozenInstanceError

import pytest

from kotowake.v3.core.types import ConstantRef, PredicateId, RoleId, SortId, SymbolId
from kotowake.v3.representation import (
    PHASE_VSA_DIMENSION,
    REAL_SCALAR_BUDGET,
    ROLE_COUNT,
    SLOT_COUNT,
    TPR_FILLER_DIMENSION,
    EncodedAtom,
    EncodingFormatError,
    M2Registry,
    M2_SEEDS,
    RepresentationArm,
    RepresentationSpec,
    encoding_from_bytes,
    encoding_to_bytes,
    make_spec,
)


EXPECTED_PUBLIC_NAMES = (
    "M2Error",
    "UnknownRepresentationToken",
    "UnsupportedM2Term",
    "EncodingFormatError",
    "RepresentationArm",
    "M2_SEEDS",
    "REAL_SCALAR_BUDGET",
    "ROLE_COUNT",
    "SLOT_COUNT",
    "TPR_FILLER_DIMENSION",
    "PHASE_VSA_DIMENSION",
    "M2Registry",
    "RepresentationSpec",
    "EncodedAtom",
    "RoleBindingEncoder",
    "make_spec",
    "encoding_to_bytes",
    "encoding_from_bytes",
    "TensorProductEncoder",
    "PhaseVsaEncoder",
    "SyntheticCase",
    "M2Corpus",
    "build_m2_corpus",
    "ArmMetrics",
    "M2Report",
    "evaluate_m2",
)


def _registry(*, reverse: bool = False) -> M2Registry:
    sort = SortId("sort.m2")
    predicates = tuple(
        PredicateId(f"predicate.p{p}.arity{arity}")
        for p in range(7)
        for arity in range(2, 8)
    )
    roles = tuple(RoleId(f"role.r{index}") for index in range(7))
    constants = tuple(ConstantRef(SymbolId(f"symbol.f{index:03d}"), sort) for index in range(64))
    if reverse:
        predicates = tuple(reversed(predicates))
        roles = tuple(reversed(roles))
        constants = tuple(reversed(constants))
    return M2Registry(predicates, roles, constants)


def _encoded(arm: RepresentationArm = RepresentationArm.TPR) -> EncodedAtom:
    registry = _registry()
    spec = make_spec(arm, 0, registry)
    if arm is RepresentationArm.TPR:
        return EncodedAtom(spec, spec.role_ids[:2], (512, 8), (0.0,) * 4096)
    return EncodedAtom(spec, spec.role_ids[:2], (2048,), (0.0,) * 2048, (0.0,) * 2048)


def test_package_public_surface_is_exact() -> None:
    import kotowake.v3.representation as representation

    assert representation.__all__ == EXPECTED_PUBLIC_NAMES


def test_fixed_constants_match_contract() -> None:
    assert M2_SEEDS == (0, 1, 2)
    assert REAL_SCALAR_BUDGET == 4096
    assert ROLE_COUNT == 7
    assert SLOT_COUNT == 8
    assert TPR_FILLER_DIMENSION == 512
    assert PHASE_VSA_DIMENSION == 2048


def test_registry_is_frozen_canonical_and_single_sort() -> None:
    registry = _registry(reverse=True)

    assert registry.predicate_ids == tuple(sorted(registry.predicate_ids, key=lambda value: value.value))
    assert registry.role_ids == tuple(sorted(registry.role_ids, key=lambda value: value.value))
    assert registry.constants == tuple(
        sorted(registry.constants, key=lambda value: (value.sort.value, value.id.value))
    )
    with pytest.raises(FrozenInstanceError):
        registry.role_ids = ()  # type: ignore[misc]


@pytest.mark.parametrize("field", ["predicate_ids", "role_ids", "constants"])
def test_registry_rejects_lists_duplicate_entries_and_wrong_counts(field: str) -> None:
    registry = _registry()
    values = {
        "predicate_ids": registry.predicate_ids,
        "role_ids": registry.role_ids,
        "constants": registry.constants,
    }
    bad_list = dict(values)
    bad_list[field] = list(values[field])
    with pytest.raises(TypeError):
        M2Registry(**bad_list)  # type: ignore[arg-type]

    bad_count = dict(values)
    bad_count[field] = values[field][:-1]
    with pytest.raises(ValueError):
        M2Registry(**bad_count)  # type: ignore[arg-type]

    duplicate = dict(values)
    duplicate[field] = values[field][:-1] + (values[field][0],)
    with pytest.raises(ValueError):
        M2Registry(**duplicate)  # type: ignore[arg-type]


def test_registry_rejects_wrong_wrappers_and_mixed_constant_sorts() -> None:
    registry = _registry()
    with pytest.raises(TypeError):
        M2Registry((RoleId("wrong"),) + registry.predicate_ids[1:], registry.role_ids, registry.constants)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        M2Registry(registry.predicate_ids, (PredicateId("wrong"),) + registry.role_ids[1:], registry.constants)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        M2Registry(registry.predicate_ids, registry.role_ids, (SymbolId("wrong"),) + registry.constants[1:])  # type: ignore[arg-type]
    mixed = registry.constants[:-1] + (
        ConstantRef(registry.constants[-1].id, SortId("sort.other")),
    )
    with pytest.raises(ValueError, match="sort"):
        M2Registry(registry.predicate_ids, registry.role_ids, mixed)


@pytest.mark.parametrize("seed", [True, -1, 3, 1.0])
def test_make_spec_rejects_invalid_seed(seed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        make_spec(RepresentationArm.TPR, seed, _registry())  # type: ignore[arg-type]


def test_make_spec_rejects_wrong_arm_or_registry_wrapper() -> None:
    with pytest.raises(TypeError):
        make_spec("tpr", 0, _registry())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        make_spec(RepresentationArm.TPR, 0, object())  # type: ignore[arg-type]


def test_spec_rejects_wrong_arm_budget_role_container_order_or_duplicates() -> None:
    registry = _registry()
    commitment = make_spec(RepresentationArm.TPR, 0, registry).registry_sha256
    with pytest.raises(TypeError):
        RepresentationSpec("tpr", 0, 4096, registry.role_ids, commitment)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RepresentationSpec(RepresentationArm.TPR, 0, 2048, registry.role_ids, commitment)
    with pytest.raises(TypeError):
        RepresentationSpec(RepresentationArm.TPR, 0, 4096, list(registry.role_ids), commitment)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RepresentationSpec(RepresentationArm.TPR, 0, 4096, tuple(reversed(registry.role_ids)), commitment)
    with pytest.raises(ValueError):
        RepresentationSpec(
            RepresentationArm.TPR,
            0,
            4096,
            registry.role_ids[:-1] + (registry.role_ids[0],),
            commitment,
        )


@pytest.mark.parametrize("commitment", [None, b"0" * 64, "0" * 63, "0" * 63 + "A", "g" * 64])
def test_spec_rejects_malformed_registry_commitment(commitment: object) -> None:
    registry = _registry()
    with pytest.raises((TypeError, ValueError)):
        RepresentationSpec(
            RepresentationArm.TPR,
            0,
            4096,
            registry.role_ids,
            commitment,  # type: ignore[arg-type]
        )


def test_registry_commitment_is_canonical_and_covers_all_registry_namespaces() -> None:
    registry = _registry()
    reversed_registry = _registry(reverse=True)
    baseline = make_spec(RepresentationArm.TPR, 0, registry).registry_sha256
    expected_document = {
        "schema": "v3-m2-registry.1",
        "predicates": [value.value for value in registry.predicate_ids],
        "roles": [value.value for value in registry.role_ids],
        "constants": [
            [value.sort.value, value.id.value] for value in registry.constants
        ],
    }
    expected_payload = json.dumps(
        expected_document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")

    assert baseline == hashlib.sha256(expected_payload).hexdigest()
    assert baseline == make_spec(RepresentationArm.TPR, 0, reversed_registry).registry_sha256
    assert len(baseline) == 64
    assert all(character in "0123456789abcdef" for character in baseline)

    predicates = (PredicateId("predicate.changed"),) + registry.predicate_ids[1:]
    changed_predicates = M2Registry(predicates, registry.role_ids, registry.constants)
    constants = (
        ConstantRef(SymbolId("symbol.changed"), registry.constants[0].sort),
    ) + registry.constants[1:]
    changed_constants = M2Registry(registry.predicate_ids, registry.role_ids, constants)
    assert make_spec(RepresentationArm.TPR, 0, changed_predicates).registry_sha256 != baseline
    assert make_spec(RepresentationArm.TPR, 0, changed_constants).registry_sha256 != baseline


def test_encoded_atom_rejects_invalid_bound_roles_shapes_and_float_payloads() -> None:
    spec = make_spec(RepresentationArm.TPR, 0, _registry())
    with pytest.raises(TypeError):
        EncodedAtom(object(), spec.role_ids[:2], (512, 8), (0.0,) * 4096)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EncodedAtom(spec, list(spec.role_ids[:2]), (512, 8), (0.0,) * 4096)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EncodedAtom(spec, spec.role_ids[:1], (512, 8), (0.0,) * 4096)
    with pytest.raises(ValueError):
        EncodedAtom(spec, (spec.role_ids[0], spec.role_ids[0]), (512, 8), (0.0,) * 4096)
    with pytest.raises(ValueError):
        EncodedAtom(spec, spec.role_ids + (RoleId("role.extra"),), (512, 8), (0.0,) * 4096)
    with pytest.raises(ValueError):
        EncodedAtom(spec, (spec.role_ids[0], RoleId("role.unknown")), (512, 8), (0.0,) * 4096)
    with pytest.raises(ValueError):
        EncodedAtom(spec, tuple(reversed(spec.role_ids[:2])), (512, 8), (0.0,) * 4096)
    with pytest.raises(TypeError):
        EncodedAtom(spec, spec.role_ids[:2], [512, 8], (0.0,) * 4096)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EncodedAtom(spec, spec.role_ids[:2], (True, 8), (0.0,) * 4096)
    with pytest.raises(ValueError):
        EncodedAtom(spec, spec.role_ids[:2], (512, 0), (0.0,) * 4096)
    with pytest.raises(ValueError):
        EncodedAtom(spec, spec.role_ids[:2], (4096,), (0.0,) * 4096)
    with pytest.raises(TypeError):
        EncodedAtom(spec, spec.role_ids[:2], (512, 8), [0.0] * 4096)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EncodedAtom(spec, spec.role_ids[:2], (512, 8), (0,) * 4096)  # type: ignore[arg-type]
    bad = (0.0,) * 4095 + (math.inf,)
    with pytest.raises(ValueError):
        EncodedAtom(spec, spec.role_ids[:2], (512, 8), bad)
    with pytest.raises(ValueError):
        EncodedAtom(spec, spec.role_ids[:2], (512, 8), (0.0,) * 4096, (0.0,))


def test_phase_encoded_atom_rejects_bad_lengths_and_nonfinite_imaginary_values() -> None:
    spec = make_spec(RepresentationArm.PHASE_VSA, 0, _registry())
    roles = spec.role_ids[:2]
    with pytest.raises(ValueError):
        EncodedAtom(spec, roles, (2048,), (0.0,) * 2047, (0.0,) * 2048)
    with pytest.raises(ValueError):
        EncodedAtom(spec, roles, (2048,), (0.0,) * 2048, (0.0,) * 2047)
    with pytest.raises(ValueError):
        EncodedAtom(spec, roles, (2048,), (0.0,) * 2048, (0.0,) * 2047 + (math.nan,))


@pytest.mark.parametrize("arm", list(RepresentationArm))
def test_canonical_serialization_round_trips_with_exact_keys_and_float_hex(arm: RepresentationArm) -> None:
    value = _encoded(arm)
    first = encoding_to_bytes(value)
    second = encoding_to_bytes(value)
    parsed = json.loads(first)

    assert first == second
    assert set(parsed) == {
        "schema",
        "arm",
        "seed",
        "real_scalar_budget",
        "role_ids",
        "registry_sha256",
        "bound_role_ids",
        "shape",
        "real",
        "imag",
    }
    assert parsed["schema"] == "v3-m2-encoding.1"
    assert parsed["role_ids"] == [role.value for role in value.spec.role_ids]
    assert parsed["registry_sha256"] == value.spec.registry_sha256
    assert parsed["bound_role_ids"] == [role.value for role in value.bound_role_ids]
    assert parsed["real"][0] == float.hex(0.0)
    assert encoding_from_bytes(first) == value
    assert encoding_to_bytes(encoding_from_bytes(first)) == first


@pytest.mark.parametrize(
    "mutation",
    [
        lambda obj: obj.pop("shape"),
        lambda obj: obj.update(extra=True),
        lambda obj: obj.update(schema="wrong"),
        lambda obj: obj.update(arm="wrong"),
        lambda obj: obj.update(seed=999),
        lambda obj: obj.update(real_scalar_budget=2048),
        lambda obj: obj.update(registry_sha256="A" * 64),
        lambda obj: obj.update(shape=[4096]),
        lambda obj: obj.update(real=["nan"] * 4096),
        lambda obj: obj.update(real=["inf"] * 4096),
        lambda obj: obj.update(real=["0x1p+999999999"] + obj["real"][1:]),
        lambda obj: obj.update(real=["0x0p+0"] * 4096),
        lambda obj: obj.update(real=["not-hex"] * 4096),
        lambda obj: obj.update(real=["0x0.0p+0"] * 4095),
        lambda obj: obj.update(imag=["0x0.0p+0"]),
        lambda obj: obj.update(role_ids=["role.r0"] * 7),
        lambda obj: obj.update(bound_role_ids=["role.r0", "role.r0"]),
        lambda obj: obj.update(bound_role_ids=["role.r0", "role.unknown"]),
        lambda obj: obj.update(bound_role_ids="role.r0"),
    ],
)
def test_decoder_fails_closed_on_malformed_documents(mutation) -> None:
    document = json.loads(encoding_to_bytes(_encoded()))
    mutation(document)
    data = json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")

    with pytest.raises(EncodingFormatError):
        encoding_from_bytes(data)


@pytest.mark.parametrize("data", [b"\xff", b"[]", b"not-json"])
def test_decoder_rejects_invalid_utf8_or_json_root(data: bytes) -> None:
    with pytest.raises(EncodingFormatError):
        encoding_from_bytes(data)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda obj: obj.update(real=obj["real"][:-1]),
        lambda obj: obj.update(imag=obj["imag"][:-1]),
        lambda obj: obj.update(imag=obj["imag"][:-1] + ["nan"]),
        lambda obj: obj.update(shape=[2047]),
    ],
)
def test_phase_decoder_rejects_length_finiteness_and_shape_mismatch(mutation) -> None:
    document = json.loads(encoding_to_bytes(_encoded(RepresentationArm.PHASE_VSA)))
    mutation(document)
    data = json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")

    with pytest.raises(EncodingFormatError):
        encoding_from_bytes(data)


def test_decoder_rejects_duplicate_json_keys_and_non_bytes_input() -> None:
    with pytest.raises(EncodingFormatError, match="duplicate"):
        encoding_from_bytes(b'{"schema":"v3-m2-encoding.1","schema":"v3-m2-encoding.1"}')
    with pytest.raises(EncodingFormatError):
        encoding_from_bytes("not-bytes")  # type: ignore[arg-type]
