"""Exact tensor-product reference arm for V3-M2."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import random

from kotowake.v3.core.types import Atom, ConstantRef, PredicateId, RoleId

from .common import (
    EncodedAtom,
    M2Error,
    M2Registry,
    RepresentationArm,
    RepresentationSpec,
    SLOT_COUNT,
    TPR_FILLER_DIMENSION,
    _require_constant,
    _require_encoding,
    _require_predicate,
    _require_role,
    _validate_atom,
    make_spec,
)


@lru_cache(maxsize=None)
def _coordinate_permutation(seed: int) -> tuple[int, ...]:
    rng_seed = int.from_bytes(
        hashlib.sha256(f"v3-m2-tpr.1|{seed}".encode("ascii")).digest()[:8],
        "big",
    )
    permutation = list(range(TPR_FILLER_DIMENSION))
    random.Random(rng_seed).shuffle(permutation)
    return tuple(permutation)


def _one_hot(coordinate: int) -> tuple[float, ...]:
    values = [0.0] * TPR_FILLER_DIMENSION
    values[coordinate] = 1.0
    return tuple(values)


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise M2Error("zero-norm TPR score")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


@dataclass(frozen=True, slots=True)
class TensorProductEncoder:
    registry: M2Registry
    spec: RepresentationSpec

    def __post_init__(self) -> None:
        if not isinstance(self.registry, M2Registry):
            raise TypeError("registry must be M2Registry")
        if not isinstance(self.spec, RepresentationSpec):
            raise TypeError("spec must be RepresentationSpec")
        if self.spec != make_spec(RepresentationArm.TPR, self.spec.seed, self.registry):
            raise M2Error("TPR spec does not match encoder registry and arm")

    def _coordinate_for_predicate(self, predicate: PredicateId) -> int:
        predicate = _require_predicate(predicate, self.registry)
        ordinal = self.registry.predicate_ids.index(predicate)
        return _coordinate_permutation(self.spec.seed)[ordinal]

    def _coordinate_for_term(self, term: ConstantRef) -> int:
        term = _require_constant(term, self.registry)
        ordinal = len(self.registry.predicate_ids) + self.registry.constants.index(term)
        return _coordinate_permutation(self.spec.seed)[ordinal]

    def _slot_for_role(self, role: RoleId) -> int:
        role = _require_role(role, self.registry)
        return 1 + self.registry.role_ids.index(role)

    def predicate_vector(self, predicate: PredicateId) -> tuple[float, ...]:
        return _one_hot(self._coordinate_for_predicate(predicate))

    def term_vector(self, term: ConstantRef) -> tuple[float, ...]:
        return _one_hot(self._coordinate_for_term(term))

    def encode_atom(self, atom: Atom) -> EncodedAtom:
        atom = _validate_atom(atom, self.registry)
        payload = [0.0] * (TPR_FILLER_DIMENSION * SLOT_COUNT)
        predicate_coordinate = self._coordinate_for_predicate(atom.signature.id)
        payload[predicate_coordinate * SLOT_COUNT] = 1.0
        for binding in atom.bindings:
            if not isinstance(binding.term, ConstantRef):
                raise M2Error("validated M2 binding did not contain ConstantRef")
            coordinate = self._coordinate_for_term(binding.term)
            slot = self._slot_for_role(binding.role)
            payload[coordinate * SLOT_COUNT + slot] = 1.0
        return EncodedAtom(
            self.spec,
            tuple(binding.role for binding in atom.bindings),
            (TPR_FILLER_DIMENSION, SLOT_COUNT),
            tuple(payload),
        )

    def _require_own_encoding(self, encoded: EncodedAtom) -> EncodedAtom:
        return _require_encoding(
            encoded,
            spec=self.spec,
            expected_shape=(TPR_FILLER_DIMENSION, SLOT_COUNT),
        )

    def contract_predicate(self, encoded: EncodedAtom) -> tuple[float, ...]:
        encoded = self._require_own_encoding(encoded)
        return tuple(encoded.real[row * SLOT_COUNT] for row in range(TPR_FILLER_DIMENSION))

    def contract_role(self, encoded: EncodedAtom, role: RoleId) -> tuple[float, ...]:
        encoded = self._require_own_encoding(encoded)
        role = _require_role(role, self.registry)
        if role not in encoded.bound_role_ids:
            raise M2Error(f"unbound role: {role.value}")
        slot = self._slot_for_role(role)
        return tuple(encoded.real[row * SLOT_COUNT + slot] for row in range(TPR_FILLER_DIMENSION))

    def score_predicate(self, encoded: EncodedAtom, candidate: PredicateId) -> float:
        candidate = _require_predicate(candidate, self.registry)
        return _cosine(self.contract_predicate(encoded), self.predicate_vector(candidate))

    def score_role(self, encoded: EncodedAtom, role: RoleId, candidate: ConstantRef) -> float:
        candidate = _require_constant(candidate, self.registry)
        return _cosine(self.contract_role(encoded, role), self.term_vector(candidate))


__all__ = ["TensorProductEncoder"]
