"""Shared, typed contracts for the fixed V3-M2 representation experiment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Protocol

from kotowake.v3.core.types import (
    Atom,
    ConstantRef,
    PredicateId,
    RoleId,
    SortId,
    SymbolId,
    VariableRef,
)


class M2Error(ValueError):
    """Base exception for the fixed M2 experiment."""


class UnknownRepresentationToken(M2Error):
    """Raised when an opaque typed token is absent from the fixed registry."""


class UnsupportedM2Term(M2Error):
    """Raised when an otherwise valid M0 term is outside the M2 scope."""


class EncodingFormatError(M2Error):
    """Raised when serialized or foreign representation data is invalid."""


class RepresentationArm(Enum):
    TPR = "tpr"
    PHASE_VSA = "phase_vsa"


M2_SEEDS: tuple[int, ...] = (0, 1, 2)
REAL_SCALAR_BUDGET: int = 4096
ROLE_COUNT: int = 7
SLOT_COUNT: int = 8
TPR_FILLER_DIMENSION: int = 512
PHASE_VSA_DIMENSION: int = 2048
_ENCODING_SCHEMA = "v3-m2-encoding.1"
_REGISTRY_SCHEMA = "v3-m2-registry.1"
_ENCODING_KEYS = {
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


def _require_tuple(value: object, label: str) -> tuple[object, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{label} must be a tuple")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be a built-in non-boolean int")
    return value


@dataclass(frozen=True, slots=True)
class M2Registry:
    predicate_ids: tuple[PredicateId, ...]
    role_ids: tuple[RoleId, ...]
    constants: tuple[ConstantRef, ...]

    def __post_init__(self) -> None:
        predicates = _require_tuple(self.predicate_ids, "predicate_ids")
        roles = _require_tuple(self.role_ids, "role_ids")
        constants = _require_tuple(self.constants, "constants")
        if len(predicates) != 42:
            raise ValueError("M2 registry requires exactly 42 predicates")
        if len(roles) != ROLE_COUNT:
            raise ValueError("M2 registry requires exactly 7 roles")
        if len(constants) != 64:
            raise ValueError("M2 registry requires exactly 64 constants")
        if any(not isinstance(value, PredicateId) for value in predicates):
            raise TypeError("predicate_ids entries must be PredicateId")
        if any(not isinstance(value, RoleId) for value in roles):
            raise TypeError("role_ids entries must be RoleId")
        if any(not isinstance(value, ConstantRef) for value in constants):
            raise TypeError("constants entries must be ConstantRef")
        if len(set(predicates)) != len(predicates):
            raise ValueError("duplicate M2 predicate")
        if len(set(roles)) != len(roles):
            raise ValueError("duplicate M2 role")
        if len(set(constants)) != len(constants):
            raise ValueError("duplicate M2 constant")
        sorts = {value.sort for value in constants}
        if len(sorts) != 1:
            raise ValueError("M2 constants must share one sort")
        object.__setattr__(self, "predicate_ids", tuple(sorted(predicates, key=lambda value: value.value)))
        object.__setattr__(self, "role_ids", tuple(sorted(roles, key=lambda value: value.value)))
        object.__setattr__(
            self,
            "constants",
            tuple(sorted(constants, key=lambda value: (value.sort.value, value.id.value))),
        )


@dataclass(frozen=True, slots=True)
class RepresentationSpec:
    arm: RepresentationArm
    seed: int
    real_scalar_budget: int
    role_ids: tuple[RoleId, ...]
    registry_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.arm, RepresentationArm):
            raise TypeError("arm must be RepresentationArm")
        seed = _require_exact_int(self.seed, "seed")
        if seed not in M2_SEEDS:
            raise ValueError("seed must be one of M2_SEEDS")
        budget = _require_exact_int(self.real_scalar_budget, "real_scalar_budget")
        if budget != REAL_SCALAR_BUDGET:
            raise ValueError("real_scalar_budget must be 4096")
        roles = _require_tuple(self.role_ids, "role_ids")
        if len(roles) != ROLE_COUNT:
            raise ValueError("RepresentationSpec requires exactly 7 roles")
        if any(not isinstance(value, RoleId) for value in roles):
            raise TypeError("role_ids entries must be RoleId")
        if len(set(roles)) != len(roles):
            raise ValueError("duplicate RepresentationSpec role")
        if tuple(sorted(roles, key=lambda value: value.value)) != roles:
            raise ValueError("RepresentationSpec roles must be in canonical order")
        if type(self.registry_sha256) is not str:
            raise TypeError("registry_sha256 must be a string")
        if len(self.registry_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.registry_sha256
        ):
            raise ValueError("registry_sha256 must be 64 lowercase hexadecimal characters")


@dataclass(frozen=True, slots=True)
class EncodedAtom:
    spec: RepresentationSpec
    bound_role_ids: tuple[RoleId, ...]
    shape: tuple[int, ...]
    real: tuple[float, ...]
    imag: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.spec, RepresentationSpec):
            raise TypeError("spec must be RepresentationSpec")
        bound_roles = _require_tuple(self.bound_role_ids, "bound_role_ids")
        if not 2 <= len(bound_roles) <= ROLE_COUNT:
            raise ValueError("bound_role_ids must contain between 2 and 7 roles")
        if any(not isinstance(value, RoleId) for value in bound_roles):
            raise TypeError("bound_role_ids entries must be RoleId")
        if len(set(bound_roles)) != len(bound_roles):
            raise ValueError("duplicate bound role")
        if tuple(sorted(bound_roles, key=lambda value: value.value)) != bound_roles:
            raise ValueError("bound_role_ids must be in canonical order")
        if any(value not in self.spec.role_ids for value in bound_roles):
            raise ValueError("bound role is absent from RepresentationSpec")

        shape = _require_tuple(self.shape, "shape")
        if any(type(value) is not int or value <= 0 for value in shape):
            raise ValueError("shape entries must be positive built-in integers")
        real = _require_tuple(self.real, "real")
        imag = _require_tuple(self.imag, "imag")
        for label, values in (("real", real), ("imag", imag)):
            if any(type(value) is not float for value in values):
                raise TypeError(f"{label} entries must be built-in float")
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"{label} entries must be finite")

        if self.spec.arm is RepresentationArm.TPR:
            if shape != (TPR_FILLER_DIMENSION, SLOT_COUNT):
                raise ValueError("TPR shape must be (512, 8)")
            if len(real) != REAL_SCALAR_BUDGET or imag:
                raise ValueError("TPR requires 4096 real values and no imaginary values")
        elif self.spec.arm is RepresentationArm.PHASE_VSA:
            if shape != (PHASE_VSA_DIMENSION,):
                raise ValueError("PHASE_VSA shape must be (2048,)")
            if len(real) != PHASE_VSA_DIMENSION or len(imag) != PHASE_VSA_DIMENSION:
                raise ValueError("PHASE_VSA requires 2048 real and 2048 imaginary values")


class RoleBindingEncoder(Protocol):
    spec: RepresentationSpec

    def encode_atom(self, atom: Atom) -> EncodedAtom: ...

    def score_predicate(self, encoded: EncodedAtom, candidate: PredicateId) -> float: ...

    def score_role(self, encoded: EncodedAtom, role: RoleId, candidate: ConstantRef) -> float: ...


def make_spec(arm: RepresentationArm, seed: int, registry: M2Registry) -> RepresentationSpec:
    if not isinstance(arm, RepresentationArm):
        raise TypeError("arm must be RepresentationArm")
    if not isinstance(registry, M2Registry):
        raise TypeError("registry must be M2Registry")
    return RepresentationSpec(
        arm,
        seed,
        REAL_SCALAR_BUDGET,
        registry.role_ids,
        _registry_sha256(registry),
    )


def _registry_sha256(registry: M2Registry) -> str:
    if not isinstance(registry, M2Registry):
        raise TypeError("registry must be M2Registry")
    document = {
        "schema": _REGISTRY_SCHEMA,
        "predicates": [predicate.value for predicate in registry.predicate_ids],
        "roles": [role.value for role in registry.role_ids],
        "constants": [
            [constant.sort.value, constant.id.value]
            for constant in registry.constants
        ],
    }
    payload = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_predicate(candidate: object, registry: M2Registry) -> PredicateId:
    if not isinstance(candidate, PredicateId):
        raise TypeError("candidate must be PredicateId")
    if candidate not in registry.predicate_ids:
        raise UnknownRepresentationToken(f"unknown predicate: {candidate.value}")
    return candidate


def _require_role(role: object, registry: M2Registry) -> RoleId:
    if not isinstance(role, RoleId):
        raise TypeError("role must be RoleId")
    if role not in registry.role_ids:
        raise UnknownRepresentationToken(f"unknown role: {role.value}")
    return role


def _require_constant(candidate: object, registry: M2Registry) -> ConstantRef:
    if not isinstance(candidate, ConstantRef):
        raise TypeError("candidate must be ConstantRef")
    if candidate not in registry.constants:
        raise UnknownRepresentationToken(f"unknown constant: {candidate.id.value}")
    return candidate


def _validate_atom(atom: object, registry: M2Registry) -> Atom:
    if not isinstance(atom, Atom):
        raise TypeError("atom must be Atom")
    if atom.signature.id not in registry.predicate_ids:
        raise UnknownRepresentationToken(f"unknown predicate: {atom.signature.id.value}")
    roles = atom.signature.roles
    if not 2 <= len(roles) <= ROLE_COUNT:
        raise M2Error("M2 signatures require between 2 and 7 roles")
    shared_sort = registry.constants[0].sort
    for role in roles:
        _require_role(role.id, registry)
        if not role.required:
            raise M2Error("M2 signature roles must all be required")
        if role.sort != shared_sort:
            raise M2Error("M2 signature roles must use the registry constant sort")
    expected_roles = tuple(role.id for role in roles)
    actual_roles = tuple(binding.role for binding in atom.bindings)
    if actual_roles != expected_roles:
        raise M2Error("M2 atom must bind every signature role exactly once")
    for binding in atom.bindings:
        if isinstance(binding.term, VariableRef):
            raise UnsupportedM2Term("M2 does not encode VariableRef")
        if not isinstance(binding.term, ConstantRef):
            raise UnsupportedM2Term("M2 encodes ConstantRef terms only")
        _require_constant(binding.term, registry)
    return atom


def _require_encoding(
    encoded: object,
    *,
    spec: RepresentationSpec,
    expected_shape: tuple[int, ...],
) -> EncodedAtom:
    if not isinstance(encoded, EncodedAtom):
        raise TypeError("encoded must be EncodedAtom")
    if encoded.spec != spec or encoded.shape != expected_shape:
        raise EncodingFormatError("encoding is foreign to this encoder")
    return encoded


def encoding_to_bytes(value: EncodedAtom) -> bytes:
    if not isinstance(value, EncodedAtom):
        raise TypeError("value must be EncodedAtom")
    document = {
        "schema": _ENCODING_SCHEMA,
        "arm": value.spec.arm.value,
        "seed": value.spec.seed,
        "real_scalar_budget": value.spec.real_scalar_budget,
        "role_ids": [role.value for role in value.spec.role_ids],
        "registry_sha256": value.spec.registry_sha256,
        "bound_role_ids": [role.value for role in value.bound_role_ids],
        "shape": list(value.shape),
        "real": [item.hex() for item in value.real],
        "imag": [item.hex() for item in value.imag],
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise EncodingFormatError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _decode_string_list(value: object, label: str) -> tuple[RoleId, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise EncodingFormatError(f"{label} must be a JSON string array")
    return tuple(RoleId(item) for item in value)


def _decode_float_list(value: object, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise EncodingFormatError(f"{label} must be a JSON hex-float string array")
    result = tuple(float.fromhex(item) for item in value)
    if any(not math.isfinite(item) for item in result):
        raise EncodingFormatError(f"{label} entries must be finite")
    if any(parsed.hex() != source for parsed, source in zip(result, value)):
        raise EncodingFormatError(f"{label} entries must use canonical float.hex form")
    return result


def encoding_from_bytes(data: bytes) -> EncodedAtom:
    if not isinstance(data, bytes):
        raise EncodingFormatError("encoded data must be bytes")
    try:
        document = json.loads(data.decode("utf-8"), object_pairs_hook=_object_without_duplicate_keys)
        if not isinstance(document, dict):
            raise EncodingFormatError("encoding JSON root must be an object")
        if set(document) != _ENCODING_KEYS:
            raise EncodingFormatError("encoding JSON has missing or extra keys")
        if document["schema"] != _ENCODING_SCHEMA:
            raise EncodingFormatError("unknown encoding schema")
        arm = RepresentationArm(document["arm"])
        role_ids = _decode_string_list(document["role_ids"], "role_ids")
        bound_role_ids = _decode_string_list(document["bound_role_ids"], "bound_role_ids")
        shape_value = document["shape"]
        if not isinstance(shape_value, list):
            raise EncodingFormatError("shape must be a JSON array")
        shape = tuple(shape_value)
        real = _decode_float_list(document["real"], "real")
        imag = _decode_float_list(document["imag"], "imag")
        spec = RepresentationSpec(
            arm,
            document["seed"],
            document["real_scalar_budget"],
            role_ids,
            document["registry_sha256"],
        )
        return EncodedAtom(spec, bound_role_ids, shape, real, imag)
    except EncodingFormatError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
    ) as error:
        raise EncodingFormatError("invalid encoded atom") from error


__all__ = [
    "EncodedAtom",
    "EncodingFormatError",
    "M2Error",
    "M2Registry",
    "M2_SEEDS",
    "PHASE_VSA_DIMENSION",
    "REAL_SCALAR_BUDGET",
    "ROLE_COUNT",
    "RepresentationArm",
    "RepresentationSpec",
    "RoleBindingEncoder",
    "SLOT_COUNT",
    "TPR_FILLER_DIMENSION",
    "UnknownRepresentationToken",
    "UnsupportedM2Term",
    "encoding_from_bytes",
    "encoding_to_bytes",
    "make_spec",
]
