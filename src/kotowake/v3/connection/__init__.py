"""Bounded interpretation-to-answer connection; no language parser."""

from .mixture import (
    AnswerBatch,
    CandidateResult,
    CandidateStatus,
    Interpretation,
    MixtureResult,
    Route,
    evaluate_batch,
)

__all__ = [
    "AnswerBatch", "CandidateResult", "CandidateStatus", "Interpretation",
    "MixtureResult", "Route", "evaluate_batch",
]

from .program import (
    SortDomain, FunctionSignature, AttributeSlot, SourceBundle, SlotQuery,
    MeaningProgram, SourceConflict, add_source,
)
from .compiler import CompiledProgram, CompilationTrace, CompileLimit, compile_program, required_cells
from .pipeline import (
    ProgramCandidate, ProgramBatch, ProgramBatchResult, ProgramStatus,
    evaluate_program_batch, select_candidate,
)

__all__ += [
    "SortDomain", "FunctionSignature", "AttributeSlot", "SourceBundle", "SlotQuery",
    "MeaningProgram", "SourceConflict", "add_source", "CompiledProgram", "CompilationTrace",
    "CompileLimit", "compile_program", "required_cells", "ProgramCandidate", "ProgramBatch",
    "ProgramBatchResult", "ProgramStatus", "evaluate_program_batch", "select_candidate",
]
