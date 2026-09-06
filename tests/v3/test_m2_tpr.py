from __future__ import annotations

from dataclasses import replace

import pytest

from kotowake.v3.core.types import (
    Atom,
    Binding,
    ConstantRef,
    PredicateId,
    PredicateSignature,
    RoleId,
    RoleSpec,
    SortId,
    SymbolId,
    VarId,
    VariableRef,
)
from kotowake.v3.representation import (
    EncodedAtom,
    EncodingFormatError,
    M2Error,
    M2Registry,
    RepresentationArm,
    TensorProductEncoder,
    UnknownRepresentationToken,
    UnsupportedM2Term,
    build_m2_corpus,
    encoding_from_bytes,
    encoding_to_bytes,
    make_spec,
)


def _encoder(seed: int = 0) -> TensorProductEncoder:
    registry = build_m2_corpus().registry
    return TensorProductEncoder(registry, make_spec(RepresentationArm.TPR, seed, registry))


def test_tpr_has_fixed_row_major_shape_and_exact_contractions() -> None:
    corpus = build_m2_corpus()
    encoder = _encoder()
    case = corpus.dev_eval[0]
    encoded = encoder.encode_atom(case.atom)

    assert encoded.shape == (512, 8)
    assert len(encoded.real) == 4096
    assert encoded.imag == ()
    assert encoded.bound_role_ids == tuple(binding.role for binding in case.atom.bindings)
    assert encoder.contract_predicate(encoded) == encoder.predicate_vector(case.atom.signature.id)
    nonzero_indexes = {
        index for index, value in enumerate(encoded.real) if value != 0.0
    }
    predicate_coordinate = encoder.predicate_vector(case.atom.signature.id).index(1.0)
    expected_indexes = {predicate_coordinate * 8}
    for binding in case.atom.bindings:
        assert isinstance(binding.term, ConstantRef)
        assert encoder.contract_role(encoded, binding.role) == encoder.term_vector(binding.term)
        assert encoder.score_role(encoded, binding.role, binding.term) == 1.0
        term_coordinate = encoder.term_vector(binding.term).index(1.0)
        role_slot = 1 + corpus.registry.role_ids.index(binding.role)
        expected_indexes.add(term_coordinate * 8 + role_slot)
    assert encoder.score_predicate(encoded, case.atom.signature.id) == 1.0
    assert nonzero_indexes == expected_indexes


def test_tpr_all_wrong_registered_candidates_score_exactly_zero() -> None:
    corpus = build_m2_corpus()
    encoder = _encoder()
    case = corpus.dev_eval[0]
    encoded = encoder.encode_atom(case.atom)
    correct_predicate = case.atom.signature.id
    binding = case.atom.bindings[0]
    assert isinstance(binding.term, ConstantRef)

    assert {
        encoder.score_predicate(encoded, candidate)
        for candidate in corpus.registry.predicate_ids
        if candidate != correct_predicate
    } == {0.0}
    assert {
        encoder.score_role(encoded, binding.role, candidate)
        for candidate in corpus.registry.constants
        if candidate != binding.term
    } == {0.0}


def test_tpr_reordered_bindings_are_byte_identical_and_role_swap_differs() -> None:
    encoder = _encoder()
    atom = build_m2_corpus().dev_eval[0].atom
    reversed_atom = Atom(atom.signature, tuple(reversed(atom.bindings)))
    bindings = list(atom.bindings)
    first, second = bindings[0], bindings[1]
    bindings[0] = Binding(first.role, second.term)
    bindings[1] = Binding(second.role, first.term)
    swapped = Atom(atom.signature, tuple(bindings))

    original_bytes = encoding_to_bytes(encoder.encode_atom(atom))
    assert encoding_to_bytes(encoder.encode_atom(reversed_atom)) == original_bytes
    assert encoding_to_bytes(encoder.encode_atom(swapped)) != original_bytes


def test_tpr_seed_changes_payload() -> None:
    corpus = build_m2_corpus()
    atom = corpus.dev_eval[0].atom
    assert encoding_to_bytes(_encoder(0).encode_atom(atom)) != encoding_to_bytes(_encoder(1).encode_atom(atom))


def test_tpr_rejects_mismatched_spec_foreign_encoding_and_unbound_role() -> None:
    corpus = build_m2_corpus()
    tpr = _encoder()
    with pytest.raises(M2Error):
        TensorProductEncoder(
            corpus.registry,
            make_spec(RepresentationArm.PHASE_VSA, 0, corpus.registry),
        )

    encoded = tpr.encode_atom(corpus.dev_eval[0].atom)
    foreign = replace(encoded, spec=make_spec(RepresentationArm.TPR, 1, corpus.registry))
    with pytest.raises(EncodingFormatError):
        tpr.contract_predicate(foreign)

    unbound = next(role for role in corpus.registry.role_ids if role not in encoded.bound_role_ids)
    with pytest.raises(M2Error, match="unbound"):
        tpr.contract_role(encoded, unbound)
    with pytest.raises(M2Error, match="unbound"):
        tpr.score_role(encoded, unbound, corpus.registry.constants[0])


def test_tpr_rejects_encoding_from_different_predicate_or_constant_registry() -> None:
    corpus = build_m2_corpus()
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
            TensorProductEncoder(
                registry,
                make_spec(RepresentationArm.TPR, 0, corpus.registry),
            )
        foreign = TensorProductEncoder(
            registry,
            make_spec(RepresentationArm.TPR, 0, registry),
        )
        with pytest.raises(EncodingFormatError):
            foreign.contract_predicate(encoded)


def test_tpr_rejects_unknown_tokens_variable_and_optional_roles() -> None:
    corpus = build_m2_corpus()
    encoder = _encoder()
    atom = corpus.dev_eval[0].atom
    with pytest.raises(UnknownRepresentationToken):
        encoder.predicate_vector(PredicateId("predicate.unknown"))
    with pytest.raises(UnknownRepresentationToken):
        encoder.term_vector(ConstantRef(SymbolId("symbol.unknown"), SortId("sort.m2")))

    variable_bindings = list(atom.bindings)
    variable_bindings[0] = Binding(
        variable_bindings[0].role,
        VariableRef(VarId("var.x"), SortId("sort.m2")),
    )
    variable_atom = Atom(atom.signature, tuple(variable_bindings))
    with pytest.raises(UnsupportedM2Term):
        encoder.encode_atom(variable_atom)

    unknown_signature = PredicateSignature(
        PredicateId("predicate.unknown"),
        atom.signature.roles,
    )
    with pytest.raises(UnknownRepresentationToken):
        encoder.encode_atom(Atom(unknown_signature, atom.bindings))

    unknown_role = RoleId("role.unknown")
    unknown_role_specs = (
        RoleSpec(unknown_role, atom.signature.roles[0].sort),
    ) + atom.signature.roles[1:]
    unknown_role_bindings = (
        Binding(unknown_role, atom.bindings[0].term),
    ) + atom.bindings[1:]
    with pytest.raises(UnknownRepresentationToken):
        encoder.encode_atom(
            Atom(
                PredicateSignature(atom.signature.id, unknown_role_specs),
                unknown_role_bindings,
            )
        )

    other_sort = SortId("sort.other")
    wrong_sort_specs = tuple(
        RoleSpec(role.id, other_sort) for role in atom.signature.roles
    )
    wrong_sort_bindings = tuple(
        Binding(
            binding.role,
            ConstantRef(SymbolId(f"other.{index}"), other_sort),
        )
        for index, binding in enumerate(atom.bindings)
    )
    with pytest.raises(M2Error, match="sort"):
        encoder.encode_atom(
            Atom(
                PredicateSignature(atom.signature.id, wrong_sort_specs),
                wrong_sort_bindings,
            )
        )

    optional_signature = PredicateSignature(
        atom.signature.id,
        tuple(
            RoleSpec(role.id, role.sort, required=False if index == 0 else True)
            for index, role in enumerate(atom.signature.roles)
        ),
    )
    optional_atom = Atom(optional_signature, atom.bindings)
    with pytest.raises(M2Error, match="required"):
        encoder.encode_atom(optional_atom)

    incomplete_optional_atom = Atom(optional_signature, atom.bindings[1:])
    with pytest.raises(M2Error, match="required"):
        encoder.encode_atom(incomplete_optional_atom)

    unary_signature = PredicateSignature(atom.signature.id, atom.signature.roles[:1])
    unary_atom = Atom(unary_signature, atom.bindings[:1])
    with pytest.raises(M2Error, match="between 2 and 7"):
        encoder.encode_atom(unary_atom)

    extra_role = RoleId("role.extra")
    eight_role_signature = PredicateSignature(
        atom.signature.id,
        tuple(
            RoleSpec(role, SortId("sort.m2"))
            for role in corpus.registry.role_ids + (extra_role,)
        ),
    )
    eight_role_bindings = tuple(
        Binding(role.id, corpus.registry.constants[index])
        for index, role in enumerate(eight_role_signature.roles)
    )
    with pytest.raises(M2Error, match="between 2 and 7"):
        encoder.encode_atom(Atom(eight_role_signature, eight_role_bindings))


def test_tpr_rejects_wrong_api_wrappers() -> None:
    corpus = build_m2_corpus()
    encoder = _encoder()
    encoded = encoder.encode_atom(corpus.dev_eval[0].atom)
    with pytest.raises(TypeError):
        encoder.predicate_vector(RoleId("role.r0"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encoder.term_vector(PredicateId("predicate.p0.arity2"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encoder.contract_predicate(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encoder.contract_role(encoded, "role.r0")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encoder.score_predicate(encoded, "predicate.p0.arity2")  # type: ignore[arg-type]


def test_typed_namespaces_with_same_printable_id_do_not_share_tpr_coordinate() -> None:
    corpus = build_m2_corpus()
    predicates = (PredicateId("x"),) + corpus.registry.predicate_ids[1:]
    constants = (
        ConstantRef(SymbolId("x"), SortId("sort.m2")),
    ) + corpus.registry.constants[1:]
    registry = M2Registry(predicates, corpus.registry.role_ids, constants)
    encoder = TensorProductEncoder(registry, make_spec(RepresentationArm.TPR, 0, registry))

    assert encoder.predicate_vector(PredicateId("x")) != encoder.term_vector(constants[0])
