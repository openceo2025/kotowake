"""Factor provenance, validated table factors, and finite factor graphs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .types import Atom, FactorId, SourceId, VarId
from .variables import EvidenceVar, GraphVar


class FactorMode(Enum):
    """How a factor entered the semantic graph."""

    DEDUCTIVE = "deductive"
    OBSERVATIONAL = "observational"
    PROBABILISTIC = "probabilistic"
    ABDUCTIVE = "abductive"


@dataclass(frozen=True, slots=True)
class FactorOrigin:
    """Source and dependence information needed before factors may be combined."""

    source_id: SourceId
    mode: FactorMode
    dependence_group: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, SourceId):
            raise TypeError("factor source_id must be SourceId")
        if not isinstance(self.mode, FactorMode):
            raise TypeError("factor mode must be FactorMode")
        if not isinstance(self.dependence_group, str):
            raise TypeError("factor dependence_group must be str")
        if not self.dependence_group or self.dependence_group != self.dependence_group.strip():
            raise ValueError("factor dependence_group must be non-empty and already trimmed")


class FactorGraphError(ValueError):
    """Base class for a graph-level structural violation."""


class DuplicateVariableId(FactorGraphError):
    """Raised when both graph variable kinds reuse one variable ID."""

    def __init__(self, variable_id: VarId) -> None:
        self.variable_id = variable_id
        super().__init__(f"duplicate variable id: {variable_id.value}")


class DuplicateFactorId(FactorGraphError):
    """Raised when a graph repeats a factor ID."""

    def __init__(self, factor_id: FactorId) -> None:
        self.factor_id = factor_id
        super().__init__(f"duplicate factor id: {factor_id.value}")


class DuplicateEvidenceAtom(FactorGraphError):
    """Raised when more than one evidence variable represents one atom."""

    def __init__(self, atom: Atom, variable_ids: tuple[VarId, ...]) -> None:
        self.atom = atom
        self.variable_ids = variable_ids
        super().__init__("duplicate evidence atom")


class UnknownVariable(FactorGraphError):
    """Raised when a factor scope names no graph variable."""

    def __init__(self, variable_id: VarId, factor_id: FactorId) -> None:
        self.variable_id = variable_id
        self.factor_id = factor_id
        super().__init__(f"unknown variable {variable_id.value} in factor {factor_id.value}")


class FactorShapeMismatch(FactorGraphError):
    """Raised when a table has a cell count different from its scope shape."""

    def __init__(self, factor_id: FactorId, expected_cells: int, actual_cells: int) -> None:
        self.factor_id = factor_id
        self.expected_cells = expected_cells
        self.actual_cells = actual_cells
        super().__init__(
            f"factor {factor_id.value} has {actual_cells} cells; expected {expected_cells}"
        )


class DependentFactorGroupError(FactorGraphError):
    """Raised when independently multiplied factors share one dependence group."""

    def __init__(self, dependence_group: str, factor_ids: tuple[FactorId, ...]) -> None:
        self.dependence_group = dependence_group
        self.factor_ids = factor_ids
        super().__init__(f"duplicate dependence group: {dependence_group}")


@dataclass(frozen=True, slots=True)
class TableFactor:
    """A flat, row-major table of log potentials over a declared scope."""

    id: FactorId
    scope: tuple[VarId, ...]
    log_potential: tuple[float, ...]
    origin: FactorOrigin

    def __post_init__(self) -> None:
        if not isinstance(self.id, FactorId):
            raise TypeError("factor id must be FactorId")
        if not isinstance(self.scope, tuple):
            raise TypeError("factor scope must be a tuple")
        if not isinstance(self.log_potential, tuple):
            raise TypeError("factor log_potential must be a tuple")
        if not isinstance(self.origin, FactorOrigin):
            raise TypeError("factor origin must be FactorOrigin")
        for variable_id in self.scope:
            if not isinstance(variable_id, VarId):
                raise TypeError("factor scope values must be VarId")
        if len(set(self.scope)) != len(self.scope):
            raise ValueError("factor scope must not contain duplicate variables")
        if not self.log_potential:
            raise ValueError("factor log_potential must be non-empty")
        for value in self.log_potential:
            if type(value) is not float:
                raise TypeError("factor log_potential values must be float")
            if math.isnan(value) or value == math.inf:
                raise ValueError("factor log_potential values must be finite or -math.inf")


@dataclass(frozen=True, slots=True)
class FactorGraph:
    """A validated, canonically ordered finite variable registry and factor set."""

    variables: tuple[GraphVar, ...]
    factors: tuple[TableFactor, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.variables, tuple):
            raise TypeError("graph variables must be a tuple")
        if not isinstance(self.factors, tuple):
            raise TypeError("graph factors must be a tuple")
        for variable in self.variables:
            if not isinstance(variable, GraphVar):
                raise TypeError("graph variables must be ValueVar or EvidenceVar")
        for factor in self.factors:
            if not isinstance(factor, TableFactor):
                raise TypeError("graph factors must be TableFactor")

        variables = tuple(sorted(self.variables, key=lambda variable: variable.id.value))
        variables_by_id: dict[VarId, GraphVar] = {}
        for variable in variables:
            if variable.id in variables_by_id:
                raise DuplicateVariableId(variable.id)
            variables_by_id[variable.id] = variable

        evidence_atoms: dict[Atom, list[VarId]] = {}
        for variable in variables:
            if isinstance(variable, EvidenceVar):
                evidence_atoms.setdefault(variable.atom, []).append(variable.id)
        duplicate_atoms = [
            (atom, tuple(sorted(variable_ids, key=lambda variable_id: variable_id.value)))
            for atom, variable_ids in evidence_atoms.items()
            if len(variable_ids) > 1
        ]
        if duplicate_atoms:
            atom, variable_ids = min(duplicate_atoms, key=lambda item: item[1][0].value)
            raise DuplicateEvidenceAtom(atom, variable_ids)

        factors = tuple(sorted(self.factors, key=lambda factor: factor.id.value))
        factor_by_id: dict[FactorId, TableFactor] = {}
        for factor in factors:
            if factor.id in factor_by_id:
                raise DuplicateFactorId(factor.id)
            factor_by_id[factor.id] = factor

        groups: dict[str, list[FactorId]] = {}
        for factor in factors:
            groups.setdefault(factor.origin.dependence_group, []).append(factor.id)
        repeated_groups = [
            (group, tuple(sorted(factor_ids, key=lambda factor_id: factor_id.value)))
            for group, factor_ids in groups.items()
            if len(factor_ids) > 1
        ]
        if repeated_groups:
            group, factor_ids = min(repeated_groups, key=lambda item: item[0])
            raise DependentFactorGroupError(group, factor_ids)

        for factor in factors:
            expected_cells = 1
            for variable_id in factor.scope:
                variable = variables_by_id.get(variable_id)
                if variable is None:
                    raise UnknownVariable(variable_id, factor.id)
                expected_cells *= len(variable.domain)
            if len(factor.log_potential) != expected_cells:
                raise FactorShapeMismatch(factor.id, expected_cells, len(factor.log_potential))

        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "factors", factors)


__all__ = [
    "DependentFactorGroupError",
    "DuplicateEvidenceAtom",
    "DuplicateFactorId",
    "DuplicateVariableId",
    "FactorGraph",
    "FactorGraphError",
    "FactorMode",
    "FactorOrigin",
    "FactorShapeMismatch",
    "TableFactor",
    "UnknownVariable",
]
