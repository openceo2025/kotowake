"""Bounded Japanese boundary for V3-M3-C.

Closed-class segmentation, particle-to-role proposal, and deterministic
enumeration of typed meaning candidates. This package proposes interpretations;
it never decides truth, ranks by a learned model, or renders an answer.
"""

from __future__ import annotations

from kotowake.v3.japanese.enumeration import REQUESTED_K, enumerate_candidates, parse
from kotowake.v3.japanese.registry import registry_document, registry_sha256
from kotowake.v3.japanese.segmentation import (
    JapaneseEnumerationError,
    SegmentationError,
    StructureError,
    Token,
    TokenKind,
    segment,
)

__all__ = (
    "JapaneseEnumerationError",
    "SegmentationError",
    "StructureError",
    "Token",
    "TokenKind",
    "REQUESTED_K",
    "segment",
    "parse",
    "enumerate_candidates",
    "registry_document",
    "registry_sha256",
)
