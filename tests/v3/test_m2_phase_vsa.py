from __future__ import annotations

import hashlib
import math
from dataclasses import replace

import pytest

from kotowake.v3.core.types import ConstantRef, PredicateId, SortId, SymbolId
from kotowake.v3.representation import (
    EncodedAtom,
    EncodingFormatError,
    M2Error,
    M2Registry,
    PhaseVsaEncoder,
    RepresentationArm,
    UnknownRepresentationToken,
    build_m2_corpus,
    encoding_from_bytes,
    encoding_to_bytes,
    make_spec,
)
from kotowake.v3.representation.phase_vsa import _bind, _normalized_similarity, _token_code, _unbind


def _encoder(seed: int = 0) -> PhaseVsaEncoder:
    registry = build_m2_corpus().registry
    return PhaseVsaEncoder(registry, make_spec(RepresentationArm.PHASE_VSA, seed, registry))


def test_phase_code_uses_exact_sha256_counter_formula() -> None:
    code = _token_code(0, "predicate", 0)
    digest = hashlib.sha256(b"v3-m2-phase-vsa.1|0|predicate|0|0").digest()
    angle = int.from_bytes(digest[:8], "big") / (2**64) * math.tau

    assert len(code) == 2048
    assert code[0] == complex(math.cos(angle), math.sin(angle))


def test_phase_binary_binding_is_commutative_and_unbundled_recovery_is_exact_enough() -> None:
    first = _token_code(0, "predicate", 0)
    second = _token_code(0, "role", 0)
    bound = _bind(first, second)

    assert bound == _bind(second, first)
    recovered = _unbind(bound, second)
    assert _normalized_similarity(recovered, first) == pytest.approx(1.0, abs=1e-12)


def test_phase_namespaces_and_seeds_produce_distinct_codes() -> None:
    assert _token_code(0, "predicate", 0) != _token_code(0, "role", 0)
    assert _token_code(0, "role", 0) != _token_code(0, "constant", 0)
    assert _token_code(0, "predicate_slot", 0) != _token_code(0, "predicate", 0)
    assert _token_code(0, "predicate", 0) != _token_code(1, "predicate", 0)


def test_phase_primitives_reject_bad_namespace_ordinal_wrappers_and_lengths() -> None:
    code = _token_code(0, "predicate", 0)
    with pytest.raises(M2Error, match="namespace"):
        _token_code(0, "unknown", 0)
    with pytest.raises(M2Error, match="non-negative"):
        _token_code(0, "predicate", -1)
    with pytest.raises(TypeError):
        _token_code(True, "predicate", 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _token_code(0, "predicate", False)  # type: ignore[arg-type]
    with pytest.raises(M2Error, match="2048"):
        _bind(code[:-1], code)
    with pytest.raises(M2Error, match="2048"):
        _unbind(code, code[:-1])
    with pytest.raises(M2Error, match="2048"):
        _normalized_similarity(code[:-1], code)


def test_phase_encoding_is_permutation_invariant_and_role_swap_sensitive() -> None:
    corpus = build_m2_corpus()
    encoder = _encoder()
    atom = corpus.dev_eval[0].atom
    from kotowake.v3.core.types import Atom, Binding

    reversed_atom = Atom(atom.signature, tuple(reversed(atom.bindings)))
    bindings = list(atom.bindings)
    first, second = bindings[0], bindings[1]
    bindings[0] = Binding(first.role, second.term)
    bindings[1] = Binding(second.role, first.term)
    swapped = Atom(atom.signature, tuple(bindings))

    encoded = encoder.encode_atom(atom)
    assert encoded.shape == (2048,)
    assert len(encoded.real) == len(encoded.imag) == 2048
    assert encoding_to_bytes(encoder.encode_atom(reversed_atom)) == encoding_to_bytes(encoded)
    assert encoding_to_bytes(encoder.encode_atom(swapped)) != encoding_to_bytes(encoded)


def test_phase_rejects_foreign_encoding_unbound_role_and_unknown_candidates() -> None:
    corpus = build_m2_corpus()
    encoder = _encoder()
    encoded = encoder.encode_atom(corpus.dev_eval[0].atom)
    foreign = replace(encoded, spec=make_spec(RepresentationArm.PHASE_VSA, 1, corpus.registry))
    with pytest.raises(EncodingFormatError):
        encoder.score_predicate(foreign, corpus.registry.predicate_ids[0])

    unbound = next(role for role in corpus.registry.role_ids if role not in encoded.bound_role_ids)
    with pytest.raises(M2Error, match="unbound"):
        encoder.score_role(encoded, unbound, corpus.registry.constants[0])
    with pytest.raises(UnknownRepresentationToken):
        encoder.score_predicate(encoded, PredicateId("predicate.unknown"))
    with pytest.raises(UnknownRepresentationToken):
        encoder.score_role(
            encoded,
            encoded.bound_role_ids[0],
            ConstantRef(SymbolId("symbol.unknown"), SortId("sort.m2")),
        )
    with pytest.raises(TypeError):
        encoder.score_role(encoded, encoded.bound_role_ids[0], "wrong")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encoder.score_predicate(encoded, "wrong")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encoder.score_role(encoded, "role.r0", corpus.registry.constants[0])  # type: ignore[arg-type]


def test_phase_rejects_mismatched_constructor_spec_and_foreign_registry_encoding() -> None:
    corpus = build_m2_corpus()
    with pytest.raises(M2Error):
        PhaseVsaEncoder(
            corpus.registry,
            make_spec(RepresentationArm.TPR, 0, corpus.registry),
        )

    source = _encoder()
    encoded = encoding_from_bytes(
        encoding_to_bytes(source.encode_atom(corpus.dev_eval[0].atom))
    )
    changed_predicates = M2Registry(
        (PredicateId("predicate.changed"),) + corpus.registry.predicate_ids[1:],
        corpus.registry.role_ids,
        corpus.registry.constants,
    )
    changed_constants = M2Registry(
        corpus.registry.predicate_ids,
        corpus.registry.role_ids,
        (
            ConstantRef(SymbolId("symbol.changed"), SortId("sort.m2")),
        ) + corpus.registry.constants[1:],
    )
    for registry in (changed_predicates, changed_constants):
        with pytest.raises(M2Error):
            PhaseVsaEncoder(
                registry,
                make_spec(RepresentationArm.PHASE_VSA, 0, corpus.registry),
            )
        foreign = PhaseVsaEncoder(
            registry,
            make_spec(RepresentationArm.PHASE_VSA, 0, registry),
        )
        with pytest.raises(EncodingFormatError):
            foreign.score_predicate(encoded, registry.predicate_ids[0])


def test_phase_zero_norm_similarity_fails_closed() -> None:
    with pytest.raises(M2Error, match="zero"):
        _normalized_similarity((0j,) * 2048, _token_code(0, "constant", 0))


def test_phase_zero_norm_actual_score_path_fails_closed() -> None:
    encoder = _encoder()
    zero = EncodedAtom(
        encoder.spec,
        encoder.spec.role_ids[:2],
        (2048,),
        (0.0,) * 2048,
        (0.0,) * 2048,
    )
    with pytest.raises(M2Error, match="zero"):
        encoder.score_predicate(zero, encoder.registry.predicate_ids[0])
    with pytest.raises(M2Error, match="zero"):
        encoder.score_role(
            zero,
            zero.bound_role_ids[0],
            encoder.registry.constants[0],
        )


def test_phase_seed_changes_payload() -> None:
    corpus = build_m2_corpus()
    atom = corpus.dev_eval[0].atom
    assert encoding_to_bytes(_encoder(0).encode_atom(atom)) != encoding_to_bytes(_encoder(1).encode_atom(atom))
