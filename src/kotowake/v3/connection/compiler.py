"""Bounded joint-table reference compiler for r1-semantic-compiler.1."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import prod

from ..core import (
    Atom, SourceId, FactorId, VarId, ValueVar, EvidenceVar, EvidenceState,
    Literal, Polarity, ConstantRef, TruthQuery, ValueQuery, FactorGraph,
    TableFactor, FactorOrigin, FactorMode,
)
from .program import MeaningProgram, SlotQuery, canonical_key


def positive_budget(value):
    if type(value) is not int:
        raise TypeError("budget must be int")
    if value <= 0:
        raise ValueError("budget must be positive")


class CompileLimit(ValueError):
    def __init__(self, required, limit):
        self.required, self.limit = required, limit
        super().__init__(f"compilation requires {required} cells; limit is {limit}")


def _atoms(program):
    atoms = {s.atom for b in program.sources for s in b.statements if isinstance(s, Literal)}
    if isinstance(program.query, TruthQuery):
        atoms.add(program.query.atom)
    return tuple(sorted(atoms, key=canonical_key))


def required_cells(program):
    if not isinstance(program, MeaningProgram):
        raise TypeError("program must be MeaningProgram")
    domains = {d.sort: d.values for d in program.domains}
    return prod(len(domains[s.function.output_sort]) for s in program.slots) * 4 ** len(_atoms(program))


@dataclass(frozen=True, slots=True)
class EvidenceMapping:
    atom: Atom
    variable_id: VarId
    state: EvidenceState
    positive_sources: tuple[SourceId, ...]
    negative_sources: tuple[SourceId, ...]


@dataclass(frozen=True, slots=True)
class CompilationTrace:
    version: str
    factor_id: FactorId
    synthetic_source_id: SourceId
    source_ids: tuple[SourceId, ...]
    slots: tuple[tuple[VarId, VarId], ...]
    evidence: tuple[EvidenceMapping, ...]


@dataclass(frozen=True, slots=True)
class CompiledProgram:
    program: MeaningProgram
    graph: FactorGraph
    query: ValueQuery | TruthQuery
    trace: CompilationTrace


def compile_program(program, *, max_cells):
    positive_budget(max_cells)
    required = required_cells(program)
    if required > max_cells:
        raise CompileLimit(required, max_cells)
    domains = {d.sort: d.values for d in program.domains}
    slots = tuple(ValueVar(VarId(f"r1.slot.{i}"), s.function.output_sort, domains[s.function.output_sort])
                  for i, s in enumerate(program.slots))
    slot_map = dict(zip((s.id for s in program.slots), slots))
    evidence = []
    for i, atom in enumerate(_atoms(program)):
        pos = tuple(b.source_id for b in program.sources if Literal(atom, Polarity.POSITIVE) in b.statements)
        neg = tuple(b.source_id for b in program.sources if Literal(atom, Polarity.NEGATIVE) in b.statements)
        evidence.append(EvidenceMapping(atom, VarId(f"r1.evidence.{i}"), EvidenceState((int(bool(pos)), int(bool(neg)))), pos, neg))
    variables = slots + tuple(EvidenceVar(e.variable_id, e.atom) for e in evidence)
    equalities = tuple(s for b in program.sources for s in b.statements if not isinstance(s, Literal))
    table = []
    for values in product(*(v.domain for v in variables)):
        assignment = dict(zip((v.id for v in variables), values))
        def resolve(term):
            return term.id if isinstance(term, ConstantRef) else assignment[slot_map[term.id].id]
        allowed = all(resolve(s.left) == resolve(s.right) for s in equalities)
        allowed = allowed and all(assignment[e.variable_id] == e.state for e in evidence)
        table.append(0.0 if allowed else float("-inf"))
    digest = sha256(canonical_key(program).encode("utf-8")).hexdigest()
    source_ids = tuple(b.source_id for b in program.sources)
    synthetic = SourceId("r1.joint." + digest)
    while synthetic in source_ids:
        synthetic = SourceId(synthetic.value + ".")
    fid = FactorId("r1.joint." + digest)
    factor = TableFactor(fid, tuple(v.id for v in variables), tuple(table),
                         FactorOrigin(synthetic, FactorMode.DEDUCTIVE, "r1.joint." + digest))
    query = ValueQuery(slot_map[program.query.slot_id]) if isinstance(program.query, SlotQuery) else program.query
    trace = CompilationTrace("r1-semantic-compiler.1", fid, synthetic, source_ids,
                             tuple((s.id, v.id) for s, v in zip(program.slots, slots)), tuple(evidence))
    return CompiledProgram(program, FactorGraph(variables, (factor,)), query, trace)
