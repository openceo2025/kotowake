"""Fixed phase-vector comparison arm for V3-M2."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math

from kotowake.v3.core.types import Atom, ConstantRef, PredicateId, RoleId

from .common import (
    EncodedAtom,
    M2Error,
    M2Registry,
    PHASE_VSA_DIMENSION,
    RepresentationArm,
    RepresentationSpec,
    _require_constant,
    _require_encoding,
    _require_predicate,
    _require_role,
    _validate_atom,
    make_spec,
)


_NAMESPACES = {"predicate", "role", "constant", "predicate_slot"}


def _token_code(seed: int, namespace: str, ordinal: int) -> tuple[complex, ...]:
    if type(seed) is not int or type(ordinal) is not int:
        raise TypeError("phase code seed and ordinal must be built-in integers")
    if namespace not in _NAMESPACES:
        raise M2Error("unknown phase-code namespace")
    if ordinal < 0:
        raise M2Error("phase-code ordinal must be non-negative")
    return _cached_token_code(seed, namespace, ordinal)


@lru_cache(maxsize=None)
def _cached_token_code(seed: int, namespace: str, ordinal: int) -> tuple[complex, ...]:
    values: list[complex] = []
    for coordinate in range(PHASE_VSA_DIMENSION):
        material = f"v3-m2-phase-vsa.1|{seed}|{namespace}|{ordinal}|{coordinate}".encode("ascii")
        fraction = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") / (2**64)
        angle = fraction * math.tau
        values.append(complex(math.cos(angle), math.sin(angle)))
    return tuple(values)


def _bind(left: tuple[complex, ...], right: tuple[complex, ...]) -> tuple[complex, ...]:
    if len(left) != PHASE_VSA_DIMENSION or len(right) != PHASE_VSA_DIMENSION:
        raise M2Error("phase bind requires two 2048-coordinate vectors")
    return tuple(a * b for a, b in zip(left, right))


def _unbind(bound: tuple[complex, ...], key: tuple[complex, ...]) -> tuple[complex, ...]:
    if len(bound) != PHASE_VSA_DIMENSION or len(key) != PHASE_VSA_DIMENSION:
        raise M2Error("phase unbind requires two 2048-coordinate vectors")
    return tuple(value * code.conjugate() for value, code in zip(bound, key))


def _normalized_similarity(left: tuple[complex, ...], right: tuple[complex, ...]) -> float:
    if len(left) != PHASE_VSA_DIMENSION or len(right) != PHASE_VSA_DIMENSION:
        raise M2Error("phase similarity requires two 2048-coordinate vectors")
    left_norm = math.sqrt(sum(value.real * value.real + value.imag * value.imag for value in left))
    right_norm = math.sqrt(sum(value.real * value.real + value.imag * value.imag for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise M2Error("zero-norm phase similarity")
    numerator = sum((a * b.conjugate()).real for a, b in zip(left, right))
    return numerator / (left_norm * right_norm)


@dataclass(frozen=True, slots=True)
class PhaseVsaEncoder:
    registry: M2Registry
    spec: RepresentationSpec

    def __post_init__(self) -> None:
        if not isinstance(self.registry, M2Registry):
            raise TypeError("registry must be M2Registry")
        if not isinstance(self.spec, RepresentationSpec):
            raise TypeError("spec must be RepresentationSpec")
        if self.spec != make_spec(RepresentationArm.PHASE_VSA, self.spec.seed, self.registry):
            raise M2Error("PHASE_VSA spec does not match encoder registry and arm")

    def _predicate_code(self, predicate: PredicateId) -> tuple[complex, ...]:
        predicate = _require_predicate(predicate, self.registry)
        return _token_code(self.spec.seed, "predicate", self.registry.predicate_ids.index(predicate))

    def _role_code(self, role: RoleId) -> tuple[complex, ...]:
        role = _require_role(role, self.registry)
        return _token_code(self.spec.seed, "role", self.registry.role_ids.index(role))

    def _constant_code(self, constant: ConstantRef) -> tuple[complex, ...]:
        constant = _require_constant(constant, self.registry)
        return _token_code(self.spec.seed, "constant", self.registry.constants.index(constant))

    def _predicate_slot_code(self) -> tuple[complex, ...]:
        return _token_code(self.spec.seed, "predicate_slot", 0)

    def encode_atom(self, atom: Atom) -> EncodedAtom:
        atom = _validate_atom(atom, self.registry)
        components = [_bind(self._predicate_code(atom.signature.id), self._predicate_slot_code())]
        for binding in atom.bindings:
            if not isinstance(binding.term, ConstantRef):
                raise M2Error("validated M2 binding did not contain ConstantRef")
            components.append(_bind(self._constant_code(binding.term), self._role_code(binding.role)))
        payload = [0j] * PHASE_VSA_DIMENSION
        for component in components:
            for coordinate, value in enumerate(component):
                payload[coordinate] += value
        return EncodedAtom(
            self.spec,
            tuple(binding.role for binding in atom.bindings),
            (PHASE_VSA_DIMENSION,),
            tuple(value.real for value in payload),
            tuple(value.imag for value in payload),
        )

    def _require_own_encoding(self, encoded: EncodedAtom) -> EncodedAtom:
        return _require_encoding(
            encoded,
            spec=self.spec,
            expected_shape=(PHASE_VSA_DIMENSION,),
        )

    def _score_bound(
        self,
        encoded: EncodedAtom,
        key: tuple[complex, ...],
        candidate: tuple[complex, ...],
    ) -> float:
        encoded = self._require_own_encoding(encoded)
        recovered_norm_squared = 0.0
        candidate_norm_squared = 0.0
        numerator = 0.0
        for real, imag, key_value, candidate_value in zip(
            encoded.real,
            encoded.imag,
            key,
            candidate,
        ):
            recovered = complex(real, imag) * key_value.conjugate()
            recovered_norm_squared += recovered.real * recovered.real + recovered.imag * recovered.imag
            candidate_norm_squared += (
                candidate_value.real * candidate_value.real
                + candidate_value.imag * candidate_value.imag
            )
            numerator += (recovered * candidate_value.conjugate()).real
        recovered_norm = math.sqrt(recovered_norm_squared)
        candidate_norm = math.sqrt(candidate_norm_squared)
        if recovered_norm == 0.0 or candidate_norm == 0.0:
            raise M2Error("zero-norm phase similarity")
        return numerator / (recovered_norm * candidate_norm)

    def score_predicate(self, encoded: EncodedAtom, candidate: PredicateId) -> float:
        candidate = _require_predicate(candidate, self.registry)
        return self._score_bound(encoded, self._predicate_slot_code(), self._predicate_code(candidate))

    def score_role(self, encoded: EncodedAtom, role: RoleId, candidate: ConstantRef) -> float:
        encoded = self._require_own_encoding(encoded)
        role = _require_role(role, self.registry)
        if role not in encoded.bound_role_ids:
            raise M2Error(f"unbound role: {role.value}")
        candidate = _require_constant(candidate, self.registry)
        return self._score_bound(encoded, self._role_code(role), self._constant_code(candidate))


__all__ = ["PhaseVsaEncoder"]
