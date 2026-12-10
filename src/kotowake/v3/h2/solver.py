"""Classical entailment for JFLD's monadic first-order formulas (standard library only).

A JFLD problem asks whether a set of facts proves, disproves or leaves open a
hypothesis. Facts and hypothesis are first-order formulas over unary predicates
and constants, with no function symbols. For this fragment entailment is
decided exactly:

1. Put the formulas in negation normal form (implications removed).
2. Replace every existential by a fresh constant. An existential here never
   depends on an enclosing universal, so the replacement needs no arguments;
   if one ever did, ``Unsupported`` is raised instead of guessing.
3. Expand every universal into a conjunction over all constants, named and
   fresh. With no function symbols this expansion is finite and preserves
   satisfiability (Herbrand).
4. Decide the propositional result with a small DPLL solver.

PROVED: facts plus the negated hypothesis are unsatisfiable. DISPROVED: facts
plus the hypothesis are unsatisfiable. If the facts alone are unsatisfiable the
result is CONTRADICTION, kept apart from both. Otherwise UNKNOWN. ``explain``
returns a minimal set of facts that still yields the result, found by deleting
facts one at a time: the trace a renderer can cite.
"""

from __future__ import annotations

from itertools import count

from ...v2.fld.formula import (Formula, FormulaAnd, FormulaAtom, FormulaImplies, FormulaNot,
                               FormulaOr, FormulaQuantifier)


LABELS = ("PROVED", "DISPROVED", "UNKNOWN", "CONTRADICTION")


class Unsupported(ValueError):
    """The formula is outside the fragment decided here."""


def _convert(formula: Formula):
    if isinstance(formula, FormulaAtom):
        return ("atom", formula.predicate, formula.term, formula.is_variable)
    if isinstance(formula, FormulaNot):
        return ("not", _convert(formula.child))
    if isinstance(formula, FormulaAnd):
        return ("and", _convert(formula.left), _convert(formula.right))
    if isinstance(formula, FormulaOr):
        return ("or", _convert(formula.left), _convert(formula.right))
    if isinstance(formula, FormulaImplies):
        return ("imp", _convert(formula.left), _convert(formula.right))
    if isinstance(formula, FormulaQuantifier):
        if formula.kind not in ("forall", "exists"):
            raise Unsupported(f"quantifier {formula.kind}")
        return ("all" if formula.kind == "forall" else "ex", formula.variable, _convert(formula.body))
    raise Unsupported(f"node {type(formula).__name__}")


def _nnf(node, positive: bool = True):
    kind = node[0]
    if kind == "atom":
        return ("lit", positive, node[1], node[2], node[3])
    if kind == "not":
        return _nnf(node[1], not positive)
    if kind == "and":
        return ("and" if positive else "or", _nnf(node[1], positive), _nnf(node[2], positive))
    if kind == "or":
        return ("or" if positive else "and", _nnf(node[1], positive), _nnf(node[2], positive))
    if kind == "imp":
        if positive:
            return ("or", _nnf(node[1], False), _nnf(node[2], True))
        return ("and", _nnf(node[1], True), _nnf(node[2], False))
    if kind in ("all", "ex"):
        flipped = {"all": "ex", "ex": "all"}[kind]
        return (kind if positive else flipped, node[1], _nnf(node[2], positive))
    raise Unsupported(kind)


def _subst(node, variable: str, value: str):
    kind = node[0]
    if kind == "lit":
        if node[4] and node[3] == variable:
            return ("lit", node[1], node[2], value, False)
        return node
    if kind in ("and", "or"):
        return (kind, _subst(node[1], variable, value), _subst(node[2], variable, value))
    if kind in ("all", "ex"):
        if node[1] == variable:
            return node
        return (kind, node[1], _subst(node[2], variable, value))
    if kind in ("AND", "OR"):
        return (kind, tuple(_subst(child, variable, value) for child in node[1]))
    raise Unsupported(kind)


def _free(node, bound=frozenset()) -> set[str]:
    kind = node[0]
    if kind == "lit":
        return {node[3]} if node[4] and node[3] not in bound else set()
    if kind in ("and", "or"):
        return _free(node[1], bound) | _free(node[2], bound)
    if kind in ("all", "ex"):
        return _free(node[2], bound | {node[1]})
    raise Unsupported(kind)


def _skolemize(node, fresh, outer=frozenset()):
    kind = node[0]
    if kind == "lit":
        return node
    if kind in ("and", "or"):
        return (kind, _skolemize(node[1], fresh, outer), _skolemize(node[2], fresh, outer))
    if kind == "all":
        return ("all", node[1], _skolemize(node[2], fresh, outer | {node[1]}))
    if kind == "ex":
        if (_free(node[2]) - {node[1]}) & outer:
            raise Unsupported("an existential depends on an enclosing universal")
        return _skolemize(_subst(node[2], node[1], next(fresh)), fresh, outer)
    raise Unsupported(kind)


def _constants(node, found: set):
    kind = node[0]
    if kind == "lit":
        if not node[4]:
            found.add(node[3])
    elif kind in ("and", "or"):
        _constants(node[1], found)
        _constants(node[2], found)
    elif kind in ("all", "ex"):
        _constants(node[2], found)
    return found


def _ground(node, constants):
    kind = node[0]
    if kind == "lit":
        if node[4]:
            raise Unsupported(f"free variable {node[3]}")
        return node
    if kind in ("and", "or"):
        return (kind, _ground(node[1], constants), _ground(node[2], constants))
    if kind == "all":
        return ("AND", tuple(_ground(_subst(node[2], node[1], c), constants) for c in constants))
    raise Unsupported(kind)


class _CNF:
    def __init__(self):
        self.atoms: dict[tuple[str, str], int] = {}
        self.clauses: list[list[int]] = []
        self.size = 0

    def var(self) -> int:
        self.size += 1
        return self.size

    def literal(self, node) -> int:
        """Plaisted-Greenbaum encoding: the formula is in NNF, so one direction suffices."""
        kind = node[0]
        if kind == "lit":
            key = (node[2], node[3])
            if key not in self.atoms:
                self.atoms[key] = self.var()
            return self.atoms[key] if node[1] else -self.atoms[key]
        children = (node[1], node[2]) if kind in ("and", "or") else node[1]
        literals = [self.literal(child) for child in children]
        top = self.var()
        if kind in ("and", "AND"):
            for literal in literals:
                self.clauses.append([-top, literal])
        else:
            self.clauses.append([-top, *literals])
        return top


def _satisfiable(clauses: list[list[int]]) -> bool:
    """CDCL: two watched literals, first-UIP clause learning, backjumping, activity-based decisions.

    A plain DPLL search (kept below as ``_satisfiable_dpll`` for cross-checking)
    explodes on a few JFLD problems; learning from each conflict avoids that.
    """
    clauses = [list(dict.fromkeys(clause)) for clause in clauses]
    clauses = [clause for clause in clauses if not any(-literal in clause for literal in clause)]
    if any(not clause for clause in clauses):
        return False
    size = max((abs(literal) for clause in clauses for literal in clause), default=0)
    value = [0] * (size + 1)
    level = [0] * (size + 1)
    reason: list[int | None] = [None] * (size + 1)
    activity = [0.0] * (size + 1)
    trail: list[int] = []
    limits: list[int] = []
    watches: dict[int, list[int]] = {}
    head = 0
    bump = 1.0

    def truth(literal: int) -> int:
        assigned = value[abs(literal)]
        return assigned if literal > 0 else -assigned

    def assign(literal: int, why: int | None) -> None:
        variable = abs(literal)
        value[variable] = 1 if literal > 0 else -1
        level[variable] = len(limits)
        reason[variable] = why
        trail.append(literal)

    for index, clause in enumerate(clauses):
        if len(clause) == 1:
            if truth(clause[0]) == -1:
                return False
            if truth(clause[0]) == 0:
                assign(clause[0], index)
        else:
            watches.setdefault(clause[0], []).append(index)
            watches.setdefault(clause[1], []).append(index)

    def propagate() -> int | None:
        nonlocal head
        while head < len(trail):
            false = -trail[head]
            head += 1
            kept, conflict = [], None
            for position, index in enumerate(watches.get(false, ())):
                if conflict is not None:
                    kept.append(index)
                    continue
                clause = clauses[index]
                if clause[0] == false:
                    clause[0], clause[1] = clause[1], clause[0]
                if truth(clause[0]) == 1:
                    kept.append(index)
                    continue
                for k in range(2, len(clause)):
                    if truth(clause[k]) != -1:
                        clause[1], clause[k] = clause[k], clause[1]
                        watches.setdefault(clause[1], []).append(index)
                        break
                else:
                    kept.append(index)
                    if truth(clause[0]) == -1:
                        conflict = index
                    else:
                        assign(clause[0], index)
            watches[false] = kept
            if conflict is not None:
                return conflict
        return None

    def analyze(conflict: int) -> tuple[list[int], int]:
        nonlocal bump
        seen, learned, pending = set(), [], 0
        clause, implied, index = clauses[conflict], None, len(trail) - 1
        current = len(limits)
        while True:
            for literal in clause:
                if literal == implied:
                    continue
                variable = abs(literal)
                if variable not in seen and level[variable] > 0:
                    seen.add(variable)
                    activity[variable] += bump
                    if level[variable] == current:
                        pending += 1
                    else:
                        learned.append(literal)
            while abs(trail[index]) not in seen:
                index -= 1
            implied = trail[index]
            index -= 1
            seen.discard(abs(implied))
            pending -= 1
            if pending == 0:
                break
            clause = clauses[reason[abs(implied)]]
        bump *= 1.05
        learned = [-implied] + learned
        if len(learned) == 1:
            return learned, 0
        deepest = max(range(1, len(learned)), key=lambda i: level[abs(learned[i])])
        learned[1], learned[deepest] = learned[deepest], learned[1]
        return learned, level[abs(learned[1])]

    def backjump(target: int) -> None:
        nonlocal head
        if len(limits) <= target:
            return
        start = limits[target]
        for literal in trail[start:]:
            value[abs(literal)] = 0
            reason[abs(literal)] = None
        del trail[start:]
        del limits[target:]
        head = len(trail)

    while True:
        conflict = propagate()
        if conflict is not None:
            if not limits:
                return False
            learned, target = analyze(conflict)
            backjump(target)
            if len(learned) == 1:
                assign(learned[0], None)
            else:
                clauses.append(learned)
                index = len(clauses) - 1
                watches.setdefault(learned[0], []).append(index)
                watches.setdefault(learned[1], []).append(index)
                assign(learned[0], index)
            continue
        free = [v for v in range(1, size + 1) if value[v] == 0]
        if not free:
            return True
        limits.append(len(trail))
        assign(-max(free, key=lambda v: activity[v]), None)


def _satisfiable_dpll(clauses: list[list[int]]) -> bool:
    """DPLL with unit propagation; clauses are lists of nonzero ints."""
    def solve(clauses: list[list[int]]) -> bool:
        while True:
            unit = next((clause[0] for clause in clauses if len(clause) == 1), None)
            if unit is None:
                break
            clauses = _assign(clauses, unit)
            if clauses is None:
                return False
        if not clauses:
            return True
        shortest = min(clauses, key=len)
        literal = shortest[0]
        for choice in (literal, -literal):
            reduced = _assign(clauses, choice)
            if reduced is not None and solve(reduced):
                return True
        return False
    return solve([list(dict.fromkeys(clause)) for clause in clauses])


def _assign(clauses, literal):
    result = []
    for clause in clauses:
        if literal in clause:
            continue
        if -literal in clause:
            reduced = [value for value in clause if value != -literal]
            if not reduced:
                return None
            result.append(reduced)
        else:
            result.append(clause)
    return result


def satisfiable(formulas) -> bool:
    """Satisfiability of a set of (already converted) formulas."""
    fresh = (f"#k{index}" for index in count(1))
    skolemized = [_skolemize(_nnf(formula), fresh) for formula in formulas]
    constants = set()
    for formula in skolemized:
        _constants(formula, constants)
    constants = sorted(constants) or ["#d"]
    cnf = _CNF()
    for formula in skolemized:
        cnf.clauses.append([cnf.literal(_ground(formula, constants))])
    return _satisfiable(cnf.clauses)


def decide(facts, hypothesis) -> str:
    """PROVED / DISPROVED / UNKNOWN / CONTRADICTION for parsed v2 formulas."""
    converted = [_convert(fact) for fact in facts]
    target = _convert(hypothesis)
    negation_possible = satisfiable(converted + [("not", target)])
    hypothesis_possible = satisfiable(converted + [target])
    if not negation_possible and not hypothesis_possible:
        return "CONTRADICTION"
    if not negation_possible:
        return "PROVED"
    if not hypothesis_possible:
        return "DISPROVED"
    return "UNKNOWN"


def explain(facts, hypothesis, label: str) -> list[int]:
    """Indices of a minimal set of facts that still give ``label`` (PROVED or DISPROVED)."""
    if label not in ("PROVED", "DISPROVED"):
        return []
    converted = [_convert(fact) for fact in facts]
    target = _convert(hypothesis)
    goal = ("not", target) if label == "PROVED" else target
    kept = list(range(len(converted)))
    for index in list(kept):
        trial = [i for i in kept if i != index]
        if not satisfiable([converted[i] for i in trial] + [goal]):
            kept = trial
    return kept


__all__ = ["LABELS", "Unsupported", "decide", "explain", "satisfiable"]
