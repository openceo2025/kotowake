"""Typed meaning-candidate primitives for the V3 Japanese semantic boundary.

This package holds only immutable containers, fail-closed validation, canonical
graph identity, and canonical serialization for an already proposed N-best
candidate set. It performs no tokenization, candidate generation, ranking,
factor inference, truth decision, clarification policy, or rendering.
"""

from __future__ import annotations

from kotowake.v3.semantics.types import (
    BoundaryRoute,
    CandidateSetError,
    ClarificationReason,
    DiagnosticCode,
    FillerIntent,
    M3Error,
    MeaningCandidate,
    MeaningCandidateSet,
    MeaningElementKind,
    MeaningElementRef,
    MeaningGraph,
    MeaningQuery,
    MeaningSerializationError,
    MeaningValidationError,
    SourceSpan,
    SourceSpanError,
    TruthIntent,
)
from kotowake.v3.semantics.validation import meaning_graph_key, meaning_graph_sha256
from kotowake.v3.semantics.serialization import candidate_set_from_bytes, candidate_set_to_bytes

__all__ = (
    "M3Error",
    "SourceSpanError",
    "MeaningValidationError",
    "CandidateSetError",
    "MeaningSerializationError",
    "DiagnosticCode",
    "MeaningElementKind",
    "BoundaryRoute",
    "ClarificationReason",
    "MeaningElementRef",
    "SourceSpan",
    "TruthIntent",
    "FillerIntent",
    "MeaningQuery",
    "MeaningGraph",
    "MeaningCandidate",
    "MeaningCandidateSet",
    "meaning_graph_key",
    "meaning_graph_sha256",
    "candidate_set_to_bytes",
    "candidate_set_from_bytes",
)
