"""Bounded R1 acceptance from injected meanings, not Japanese parsing."""
from dataclasses import replace
from fractions import Fraction
from itertools import combinations

import pytest

from kotowake.v3.core import (
    SortId, SymbolId, VarId, PredicateId, SourceId, ConstantRef, VariableRef,
    TypedEquality, Literal, Polarity, TruthQuery, Atom, Binding, RoleId,
    RoleSpec, PredicateSignature, EvidenceState, infer_exact, NoConsistentAssignment,
)
from kotowake.v3.connection.program import (
    SortDomain, FunctionSignature, AttributeSlot, SourceBundle, SlotQuery,
    MeaningProgram, SourceConflict, add_source,
)
from kotowake.v3.connection.compiler import compile_program, required_cells, CompileLimit
from kotowake.v3.connection.pipeline import (
    ProgramCandidate, ProgramBatch, ProgramStatus, evaluate_program_batch, select_candidate,
)
from kotowake.v3.connection.mixture import Route


def example(name="haru", prefix="", nuisance=False):
    def sym(s): return SymbolId(prefix + s)
    entity, label = SortId(prefix + "entity"), SortId(prefix + "label")
    domains = (SortDomain(entity, tuple(sym(s) for s in ("me", "dog", "other"))),
               SortDomain(label, (sym("aki"), sym("haru"))))
    function = FunctionSignature(PredicateId(prefix + "attribute"), entity, label)
    slots = tuple(AttributeSlot(VarId(prefix + s), function, ConstantRef(sym(e), entity))
                  for s, e in (("a", "me"), ("b", "dog")))
    if nuisance:
        slots += (AttributeSlot(VarId(prefix + "extra"), function, ConstantRef(sym("other"), entity)),)
    a, b = (VariableRef(s.id, label) for s in slots[:2])
    atom = Atom(PredicateSignature(PredicateId(prefix + "owns"), (
        RoleSpec(RoleId("owner"), entity), RoleSpec(RoleId("owned"), entity))), (
        Binding(RoleId("owner"), ConstantRef(sym("me"), entity)),
        Binding(RoleId("owned"), ConstantRef(sym("dog"), entity))))
    statements = (TypedEquality(a, ConstantRef(sym(name), label)), TypedEquality(a, b), Literal(atom, Polarity.POSITIVE))
    return MeaningProgram(domains, slots, (SourceBundle(SourceId(prefix + "utterance"), statements),), SlotQuery(slots[1].id))


def run(*programs, complete=True, weights=None, **budgets):
    weights = weights or (Fraction(1, len(programs)),) * len(programs)
    batch = ProgramBatch("question", tuple(ProgramCandidate(str(i), p, w) for i, (p, w) in enumerate(zip(programs, weights))), complete)
    return evaluate_program_batch(batch, **dict(max_compile_cells=10000, max_assignments=10000, max_total_assignments=20000, **budgets))


def test_c1_name_propagation_and_source_trace():
    p = example()
    result = run(p)
    assert result.mixture.route is Route.ANSWER
    assert result.mixture.answer == SymbolId("haru")
    compiled = result.compilations[0]
    assert compiled.program == p
    assert compiled.trace.source_ids == (SourceId("utterance"),)
    assert compiled.graph.factors[0].id == compiled.trace.factor_id
    assert result.mixture.candidates[0].inference.trace is not None
    assert len(compiled.graph.factors) == 1


def test_c2_same_answer_and_c3_disagreement():
    from kotowake.v3.connection.semantic_demo import injected_world
    same = injected_world("ハル")
    assert same[0].query != same[1].query
    assert run(*same).mixture.route is Route.ANSWER
    result = run(*injected_world())
    assert result.mixture.route is Route.CLARIFY
    assert result.mixture.masses == pytest.approx((.5, .5), abs=1e-12, rel=0)


def test_demo_all_routes_and_json():
    import json
    from kotowake.v3.connection.semantic_demo import demo_report
    report = demo_report()
    json.dumps(report, allow_nan=False)
    cases = {c["id"]: c["result"] for c in report["cases"]}
    for key in ("C1", "C2", "C4", "C6", "C7"):
        assert cases[key]["mixture"]["route"] == "ANSWER"
    assert cases["C3"]["mixture"]["route"] == "CLARIFY"
    assert cases["C5-N"]["mixture"]["route"] == "UNKNOWN"
    assert cases["C5-B"]["mixture"]["route"] == "CONTRADICTION"
    assert cases["C8-compile"]["status"] == "COMPILE_LIMIT"
    assert cases["C8-inconsistent"]["mixture"]["route"] == "INCONSISTENT"
    assert cases["C8-missing"]["mixture"]["route"] == "INCOMPLETE"
    assert len(report["rejections"]) == 2


def test_c4_explicit_selection_only_complete_interpretation():
    batch = ProgramBatch("q", (ProgramCandidate("a", example(), Fraction(1, 2)),
                                ProgramCandidate("b", example("aki"), Fraction(1, 2))), True)
    selected = select_candidate(batch, "b")
    assert selected.candidates[0].weight == 1
    assert run(selected.candidates[0].program).mixture.answer == SymbolId("aki")
    assert len(batch.candidates) == 2
    with pytest.raises(ValueError): select_candidate(replace(batch, search_complete=False), "a")
    with pytest.raises(ValueError): select_candidate(batch, "missing")


@pytest.mark.parametrize("polarities,state,route", [
    ((), EvidenceState.N, Route.UNKNOWN), ((Polarity.POSITIVE,), EvidenceState.T, Route.ANSWER),
    ((Polarity.NEGATIVE,), EvidenceState.F, Route.ANSWER),
    ((Polarity.POSITIVE, Polarity.NEGATIVE), EvidenceState.B, Route.CONTRADICTION),
])
def test_c5_four_observation_states(polarities, state, route):
    p = example()
    atom = next(s.atom for s in p.sources[0].statements if isinstance(s, Literal))
    p = replace(p, sources=(SourceBundle(SourceId("observation"), tuple(Literal(atom, x) for x in polarities)),), query=TruthQuery(atom))
    result = run(p)
    assert result.mixture.route is route
    assert result.mixture.masses[tuple(EvidenceState).index(state)] == pytest.approx(1, abs=1e-12, rel=0)


def test_c6_source_replay_and_conflict():
    p = example()
    assert add_source(p, p.sources[0]) == p
    reordered = SourceBundle(p.sources[0].source_id, tuple(reversed(p.sources[0].statements)) * 2)
    assert add_source(p, reordered) == p
    with pytest.raises(SourceConflict): add_source(p, SourceBundle(p.sources[0].source_id, ()))
    assert compile_program(p, max_cells=100).graph == compile_program(add_source(p, reordered), max_cells=100).graph


def test_c7_permutations_renaming_and_nuisance():
    p = example()
    reversed_statements = tuple(TypedEquality(s.right, s.left) if isinstance(s, TypedEquality) else s for s in p.sources[0].statements)
    permuted = MeaningProgram(tuple(reversed(p.domains)), tuple(reversed(p.slots)),
                              (SourceBundle(p.sources[0].source_id, reversed_statements),), p.query)
    assert permuted == p
    assert compile_program(p, max_cells=100) == compile_program(permuted, max_cells=100)
    assert run(example(prefix="opaque."), example(prefix="opaque.", nuisance=True)).mixture.answer == SymbolId("opaque.haru")
    assert run(example(nuisance=True)).mixture.masses == run(p).mixture.masses


def test_c8_compile_limit_precedes_allocation(monkeypatch):
    import kotowake.v3.connection.pipeline as pipeline
    p = example()
    batch = ProgramBatch("q", (ProgramCandidate("a", p, Fraction(1)),), True)
    def forbidden(*args, **kwargs): raise AssertionError("must not compile or infer")
    monkeypatch.setattr(pipeline, "compile_program", forbidden)
    monkeypatch.setattr(pipeline, "evaluate_batch", forbidden)
    result = evaluate_program_batch(batch, max_compile_cells=1, max_assignments=100, max_total_assignments=100)
    assert result.status is ProgramStatus.COMPILE_LIMIT
    assert result.mixture is None and result.compilations == () and result.unresolved_mass == 1
    with pytest.raises(CompileLimit) as exc: compile_program(p, max_cells=1)
    assert exc.value.required == required_cells(p) == 16


def test_c8_missing_mass_inference_limit_and_inconsistent():
    p = example()
    incomplete = run(p, complete=False, weights=(Fraction(1, 2),))
    assert incomplete.mixture.route is Route.INCOMPLETE and incomplete.unresolved_mass == Fraction(1, 2)
    batch = ProgramBatch("q", (ProgramCandidate("a", p, Fraction(1)),), True)
    limited = evaluate_program_batch(batch, max_compile_cells=100, max_assignments=1, max_total_assignments=100)
    assert limited.mixture.route is Route.INCOMPLETE and limited.unresolved_mass == 1
    constant = ConstantRef(SymbolId("aki"), SortId("label"))
    contradiction = SourceBundle(SourceId("conflict"), (TypedEquality(VariableRef(VarId("b"), SortId("label")), constant),))
    result = run(add_source(p, contradiction))
    assert result.mixture.route is Route.INCONSISTENT
    assert result.mixture.answer is None


def test_role_swap_is_not_same_atom():
    p = example()
    atom = next(s.atom for s in p.sources[0].statements if isinstance(s, Literal))
    swapped = Atom(atom.signature, tuple(Binding(b.role, atom.bindings[1-i].term) for i, b in enumerate(atom.bindings)))
    assert swapped != atom
    assert run(replace(p, query=TruthQuery(swapped))).mixture.route is Route.UNKNOWN


@pytest.mark.parametrize("mutation", ["slot", "constant", "variable", "function", "nonground", "query", "predicate"])
def test_invalid_program_rejected(mutation):
    p = example()
    with pytest.raises((ValueError, TypeError)):
        if mutation == "slot": replace(p, slots=p.slots * 2)
        elif mutation == "constant": replace(p, slots=(replace(p.slots[0], entity=ConstantRef(SymbolId("absent"), p.slots[0].entity.sort)),))
        elif mutation == "variable": add_source(p, SourceBundle(SourceId("bad"), (TypedEquality(VariableRef(VarId("missing"), SortId("label")), ConstantRef(SymbolId("aki"), SortId("label"))),)))
        elif mutation == "function": replace(p, slots=p.slots + (replace(p.slots[0], id=VarId("new")),))
        elif mutation == "query": replace(p, query=SlotQuery(VarId("absent")))
        else:
            a = next(s.atom for s in p.sources[0].statements if isinstance(s, Literal))
            if mutation == "nonground":
                a = Atom(a.signature, tuple(Binding(b.role, VariableRef(VarId("x"), b.term.sort)) for b in a.bindings))
            else:
                a = Atom(PredicateSignature(p.slots[0].function.id, a.signature.roles), a.bindings)
            replace(p, query=TruthQuery(a))


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5])
def test_invalid_budgets(bad):
    with pytest.raises((TypeError, ValueError)): compile_program(example(), max_cells=bad)


def test_independent_reference_across_equality_networks():
    from kotowake.v3.connection.reference import evaluate_reference
    p = example(nuisance=True)
    sort = SortId("label")
    terms = tuple(VariableRef(s.id, sort) for s in p.slots) + tuple(ConstantRef(v, sort) for v in p.domains[1].values)
    edges = tuple(TypedEquality(a, b) for a, b in combinations(terms, 2))
    for selected in ((), *((e,) for e in edges), *combinations(edges, 2)):
        case = replace(p, sources=(SourceBundle(SourceId("network"), tuple(selected)),))
        reference = evaluate_reference(case)
        compiled = compile_program(case, max_cells=100)
        if reference.inconsistent:
            with pytest.raises(NoConsistentAssignment): infer_exact(compiled.graph, compiled.query, max_assignments=100)
        else:
            result = infer_exact(compiled.graph, compiled.query, max_assignments=100)
            assert result.posterior.domain == reference.domain
            assert result.posterior.probabilities == pytest.approx(tuple(float(x) for x in reference.probabilities), abs=1e-12, rel=0)


def test_unbound_optional_role_requires_registered_sort():
    p = example()
    atom = Atom(PredicateSignature(PredicateId("optional"), (RoleSpec(RoleId("place"), SortId("unregistered"), required=False),)), ())
    with pytest.raises(ValueError, match="role sort"):
        replace(p, query=TruthQuery(atom))


def test_all_identifier_bijection():
    from dataclasses import fields, is_dataclass
    ids = (SortId, SymbolId, VarId, PredicateId, SourceId, RoleId)
    def rename(value):
        if isinstance(value, ids):
            return type(value)("opaque::" + value.value[::-1])
        if isinstance(value, tuple):
            return tuple(rename(v) for v in value)
        if is_dataclass(value):
            return type(value)(**{f.name: rename(getattr(value, f.name)) for f in fields(value)})
        return value
    original = run(example()).mixture
    renamed = run(rename(example())).mixture
    assert renamed.route is original.route
    assert renamed.answer == rename(original.answer)
    assert {rename(v): p for v, p in zip(original.domain, original.masses)} == dict(zip(renamed.domain, renamed.masses))


def test_program_batch_preflight_and_bad_inputs(monkeypatch):
    p = example()
    with pytest.raises(ValueError): ProgramBatch("q", (), True)
    with pytest.raises(TypeError): ProgramCandidate("a", p, 1.0)
    with pytest.raises(ValueError): ProgramBatch("q", (ProgramCandidate("a", p, Fraction(1, 2)),), True)
    atom = next(s.atom for s in p.sources[0].statements if isinstance(s, Literal))
    with pytest.raises(ValueError): ProgramBatch("q", (ProgramCandidate("a", p, Fraction(1, 2)), ProgramCandidate("b", replace(p, query=TruthQuery(atom)), Fraction(1, 2))), True)
    import kotowake.v3.connection.pipeline as pipeline
    def forbidden(*args, **kwargs): raise AssertionError("no partial compilation")
    monkeypatch.setattr(pipeline, "compile_program", forbidden)
    batch = ProgramBatch("q", (ProgramCandidate("a", p, Fraction(1, 2)), ProgramCandidate("b", p, Fraction(1, 2))), True)
    result = evaluate_program_batch(batch, max_compile_cells=16, max_assignments=100, max_total_assignments=100)
    assert result.required_cells == 32 and result.status is ProgramStatus.COMPILE_LIMIT


def test_evidence_compiler_matches_independent_reference():
    from kotowake.v3.connection.reference import evaluate_reference
    p = example()
    atom = next(s.atom for s in p.sources[0].statements if isinstance(s, Literal))
    for polarities in ((), (Polarity.POSITIVE,), (Polarity.NEGATIVE,), tuple(Polarity)):
        case = replace(p, slots=(), sources=(SourceBundle(SourceId("observed"), tuple(Literal(atom, pol) for pol in polarities)),), query=TruthQuery(atom))
        compiled = compile_program(case, max_cells=100)
        expected = evaluate_reference(case)
        actual = infer_exact(compiled.graph, compiled.query, max_assignments=100).posterior
        assert actual.domain == expected.domain
        assert actual.probabilities == pytest.approx(tuple(map(float, expected.probabilities)), abs=1e-12, rel=0)


def test_demo_module_stdout_is_json():
    import json
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-m", "kotowake.v3.connection.semantic_demo"], capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["input_mode"] == "injected_meaning_not_natural_language"
    assert not result.stderr
