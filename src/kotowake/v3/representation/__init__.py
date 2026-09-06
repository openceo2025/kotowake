"""Fixed role-binding representations for the bounded V3-M2 experiment."""

from .common import (
    PHASE_VSA_DIMENSION,
    REAL_SCALAR_BUDGET,
    ROLE_COUNT,
    SLOT_COUNT,
    TPR_FILLER_DIMENSION,
    EncodedAtom,
    EncodingFormatError,
    M2Error,
    M2Registry,
    M2_SEEDS,
    RepresentationArm,
    RepresentationSpec,
    RoleBindingEncoder,
    UnknownRepresentationToken,
    UnsupportedM2Term,
    encoding_from_bytes,
    encoding_to_bytes,
    make_spec,
)
from .evaluation import ArmMetrics, M2Report, evaluate_m2
from .phase_vsa import PhaseVsaEncoder
from .synthetic import M2Corpus, SyntheticCase, build_m2_corpus
from .tpr import TensorProductEncoder


__all__ = (
    "M2Error",
    "UnknownRepresentationToken",
    "UnsupportedM2Term",
    "EncodingFormatError",
    "RepresentationArm",
    "M2_SEEDS",
    "REAL_SCALAR_BUDGET",
    "ROLE_COUNT",
    "SLOT_COUNT",
    "TPR_FILLER_DIMENSION",
    "PHASE_VSA_DIMENSION",
    "M2Registry",
    "RepresentationSpec",
    "EncodedAtom",
    "RoleBindingEncoder",
    "make_spec",
    "encoding_to_bytes",
    "encoding_from_bytes",
    "TensorProductEncoder",
    "PhaseVsaEncoder",
    "SyntheticCase",
    "M2Corpus",
    "build_m2_corpus",
    "ArmMetrics",
    "M2Report",
    "evaluate_m2",
)
