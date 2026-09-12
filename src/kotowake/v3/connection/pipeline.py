"""All-or-nothing compilation followed by the unchanged R1-A mixture."""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .program import MeaningProgram, answer_space
from .compiler import CompiledProgram, compile_program, required_cells, positive_budget
from .mixture import AnswerBatch, Interpretation, MixtureResult, evaluate_batch


def _identifier(value):
    if type(value) is not str:
        raise TypeError("identifier must be str")
    if not value or value.strip() != value:
        raise ValueError("identifier must be nonempty and trimmed")


@dataclass(frozen=True, slots=True)
class ProgramCandidate:
    candidate_id: str
    program: MeaningProgram
    weight: Fraction

    def __post_init__(self):
        _identifier(self.candidate_id)
        if not isinstance(self.program, MeaningProgram):
            raise TypeError("program must be MeaningProgram")
        if type(self.weight) is not Fraction:
            raise TypeError("weight must be Fraction")
        if not 0 < self.weight <= 1 or float(self.weight) == 0.0:
            raise ValueError("weight must be positive, at most one and float-representable")


@dataclass(frozen=True, slots=True)
class ProgramBatch:
    question_id: str
    candidates: tuple[ProgramCandidate, ...]
    search_complete: bool

    def __post_init__(self):
        _identifier(self.question_id)
        if type(self.search_complete) is not bool:
            raise TypeError("search_complete must be bool")
        if type(self.candidates) is not tuple or any(not isinstance(c, ProgramCandidate) for c in self.candidates):
            raise TypeError("candidates must be a tuple of ProgramCandidate")
        if not self.candidates or len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("candidates must be nonempty with unique IDs")
        mass = sum((c.weight for c in self.candidates), Fraction(0))
        if mass > 1 or (self.search_complete and mass != 1):
            raise ValueError("invalid absolute candidate mass")
        space = answer_space(self.candidates[0].program)
        if any(answer_space(c.program) != space for c in self.candidates):
            raise ValueError("incompatible typed answer spaces")
        object.__setattr__(self, "candidates", tuple(sorted(self.candidates, key=lambda c: c.candidate_id)))


class ProgramStatus(Enum):
    EVALUATED = "EVALUATED"
    COMPILE_LIMIT = "COMPILE_LIMIT"


@dataclass(frozen=True, slots=True)
class ProgramBatchResult:
    status: ProgramStatus
    mixture: MixtureResult | None
    compilations: tuple[CompiledProgram, ...]
    required_cells: int
    unresolved_mass: Fraction


def evaluate_program_batch(batch, *, max_compile_cells, max_assignments, max_total_assignments):
    if not isinstance(batch, ProgramBatch):
        raise TypeError("batch must be ProgramBatch")
    for budget in (max_compile_cells, max_assignments, max_total_assignments):
        positive_budget(budget)
    required = sum(required_cells(c.program) for c in batch.candidates)
    if required > max_compile_cells:
        return ProgramBatchResult(ProgramStatus.COMPILE_LIMIT, None, (), required, Fraction(1))
    compiled = tuple(compile_program(c.program, max_cells=max_compile_cells) for c in batch.candidates)
    interpretations = tuple(Interpretation(c.candidate_id, p.graph, p.query, c.weight)
                            for c, p in zip(batch.candidates, compiled))
    mixture = evaluate_batch(AnswerBatch(batch.question_id, interpretations, batch.search_complete),
                             max_assignments=max_assignments, max_total_assignments=max_total_assignments)
    return ProgramBatchResult(ProgramStatus.EVALUATED, mixture, compiled, required, mixture.unresolved_mass)


def select_candidate(batch, candidate_id):
    """Caller explicitly chooses the entire interpretation, not a partial reading."""
    if not isinstance(batch, ProgramBatch):
        raise TypeError("batch must be ProgramBatch")
    _identifier(candidate_id)
    if not batch.search_complete:
        raise ValueError("cannot discard unsearched interpretations")
    selected = next((c for c in batch.candidates if c.candidate_id == candidate_id), None)
    if selected is None:
        raise ValueError("unknown candidate ID")
    return ProgramBatch(batch.question_id, (ProgramCandidate(selected.candidate_id, selected.program, Fraction(1)),), True)
