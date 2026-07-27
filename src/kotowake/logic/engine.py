"""前向き連鎖推論エンジン。

設計は CLAUDE.md §2.3-§2.4 に従う:

- M1: 基礎アトム、明示的な真/偽、例外規則、優先度、証明列、不足前提。
- M3: 規則条件・結論に Datalog 変数を許す。ただしここで扱う「偽条件」は
  negation-as-failure ではなく、状態内に明示的な 偽/推定偽 があることを要求する。
- L4/L5: 有限ドメイン上の存在/全称質問、排他的限定、明示スコープでの
  negation-as-failure と閉世界宣言を扱う。
- L6: 数値・日付・集合制約を専用 evaluator に渡し、結果を Trace に残す。

初期実装では半ナイーブ評価や完全な再帰的層化否定を急がない。リポジトリの規模では、
全規則を各ラウンドで評価し、状態が固定点に達するまで回す方が単純で検証しやすい。
最適化は意味論が固まってから追加する。

- 衝突解決の優先順位（M1 と同じ）:
    1. 明示的優先宣言
    2. 明示事実 > 導出結果
    3. 例外規則 > 通常規則
    4. 確定 > 推定
    5. 併合表
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from .atoms import Atom, Variable
from .constraints import evaluate_constraint, is_constraint_atom
from .trace import (
    ConflictResolution,
    FactAssertion,
    RuleFiring,
    SolverEvaluation,
    TraceStep,
)
from .truth_values import (
    NEGATIVE,
    POSITIVE,
    PRESUMED,
    Evidence,
    TruthValue,
    fold_evidence,
    strength,
    weaken,
)

KIND_FACT = "事実"
KIND_RULE = "規則"
KIND_EXCEPTION = "例外"
KIND_CLOSED_WORLD = "閉世界"
KIND_FOCUS = "限定"

MODE_ASSERTED = "asserted"
MODE_NAF = "naf"
QUANTIFIER_EXISTS = "存在"
QUANTIFIER_FORALL = "全称"

_MAX_ROUNDS = 200
_MISSING_DEPTH = 5


class EngineError(Exception):
    pass


@dataclass(frozen=True)
class Condition:
    atom: Atom
    expected: TruthValue
    mode: str = MODE_ASSERTED

    def __str__(self) -> str:
        prefix = "未証明 " if self.mode == MODE_NAF else ""
        return f"{prefix}{self.atom} = {self.expected}"

    @property
    def is_naf(self) -> bool:
        return self.mode == MODE_NAF


@dataclass(frozen=True)
class QuantifiedQuery:
    query_id: str
    quantifier: str
    variable: Variable
    domain_predicate: str
    atom: Atom
    expected: TruthValue = TruthValue.TRUE
    domain_role: str = "主体"

    @property
    def display_atom(self) -> Atom:
        return Atom.make(
            self.quantifier,
            {
                "変数": str(self.variable),
                "範囲": self.domain_predicate,
                "命題": str(self.atom),
                "期待": str(self.expected),
            },
        )

    def __str__(self) -> str:
        return f"{self.atom} = {self.expected}"


@dataclass(frozen=True)
class Fact:
    fact_id: str
    atom: Atom
    value: TruthValue


@dataclass(frozen=True)
class Rule:
    rule_id: str
    kind: str
    conditions: tuple[Condition, ...]
    conclusion: Atom
    value: TruthValue

    @property
    def has_variables(self) -> bool:
        """変数を含む規則か。"""
        return any(
            c.atom.variables for c in self.conditions
        ) or bool(self.conclusion.variables)

    @property
    def negated_predicates(self) -> frozenset[str]:
        return frozenset(
            c.atom.predicate for c in self.conditions
            if c.expected is TruthValue.FALSE
        )

    @property
    def has_naf(self) -> bool:
        return any(c.is_naf for c in self.conditions)


@dataclass(frozen=True)
class Claim:
    """あるアトムの真理値に対する1つの主張。"""

    source_id: str
    source_kind: str
    value: TruthValue
    used: tuple[tuple[Atom, TruthValue], ...] = ()
    weakened: bool = False


@dataclass(frozen=True)
class Firing:
    """規則の1回の発火。変数規則では異なる束縛で複数回発火しうる。"""

    rule_id: str
    conclusion_atom: Atom  # 基礎化済みの結論アトム
    claim: Claim


@dataclass(frozen=True)
class MissingPremise:
    atom: Atom
    via_rule: str


@dataclass(frozen=True)
class QueryResult:
    atom: Atom
    value: TruthValue
    trace: tuple[TraceStep, ...]
    missing: tuple[MissingPremise, ...]

    @property
    def determined(self) -> bool:
        return self.value is not TruthValue.UNKNOWN


# ---------------------------------------------------------------------------
# 単一化
# ---------------------------------------------------------------------------

def unify(pattern: Atom, ground: Atom) -> dict[Variable, str] | None:
    """pattern（変数を含みうる）を ground（基礎アトム）に単一化する。"""
    if not ground.is_ground:
        return None
    if pattern.predicate != ground.predicate:
        return None
    if pattern.modality != ground.modality:
        return None

    bindings: dict[Variable, str] = {}
    pattern_args = dict(pattern.args)
    ground_args = dict(ground.args)

    if set(pattern_args) != set(ground_args):
        return None

    for role, pat_val in pattern_args.items():
        g_val = ground_args[role]
        if isinstance(pat_val, Variable):
            if pat_val in bindings:
                if bindings[pat_val] != g_val:
                    return None
            else:
                bindings[pat_val] = g_val
        elif pat_val != g_val:
            return None

    return bindings


# ---------------------------------------------------------------------------
# 条件充足と衝突解決
# ---------------------------------------------------------------------------

def _opposed(a: TruthValue, b: TruthValue) -> bool:
    return (a in POSITIVE and b in NEGATIVE) or (a in NEGATIVE and b in POSITIVE)


def _has_polarity_conflict(claims: Sequence[Claim]) -> bool:
    return any(c.value in POSITIVE for c in claims) and any(
        c.value in NEGATIVE for c in claims
    )


def _resolve(
    atom: Atom,
    claims: Sequence[Claim],
    priorities: frozenset[tuple[str, str]],
    trace_out: list[TraceStep] | None,
) -> TruthValue:
    survivors = list(claims)

    def drop(loser_pred, reason: str) -> None:
        nonlocal survivors
        losers = [c for c in survivors if loser_pred(c)]
        if not losers:
            return
        winners = [c for c in survivors if c not in losers]
        survivors = winners
        if trace_out is not None:
            evidence = _fold(winners)
            # 退けられた主張が持っていた反対方向の証拠量を記録する。
            # 結論には現れないが、捨ててはならない情報（CLAUDE.md §4）。
            contrary = evidence.merge(_fold(losers)).tension
            trace_out.append(
                ConflictResolution(
                    atom,
                    tuple(dict.fromkeys(c.source_id for c in winners)),
                    tuple(dict.fromkeys(c.source_id for c in losers)),
                    reason,
                    evidence.collapse(),
                    tension=contrary,
                )
            )

    def _fold(cs: Sequence[Claim]) -> Evidence:
        """主張列を bilattice 上で併合する。畳む前の点を返すので緊張が残る。"""
        return fold_evidence(c.value for c in cs)

    if _has_polarity_conflict(survivors):
        drop(
            lambda c: any(
                _opposed(c.value, o.value)
                and (o.source_id, c.source_id) in priorities
                for o in survivors
            ),
            "明示的優先",
        )

    if _has_polarity_conflict(survivors):
        facts = [c for c in survivors if c.source_kind in {KIND_FACT, KIND_FOCUS}]
        drop(
            lambda c: c.source_kind not in {KIND_FACT, KIND_FOCUS}
            and any(_opposed(c.value, f.value) for f in facts),
            "事実の優先",
        )

    if _has_polarity_conflict(survivors):
        exceptions = [c for c in survivors if c.source_kind == KIND_EXCEPTION]
        drop(
            lambda c: c.source_kind == KIND_RULE
            and any(_opposed(c.value, e.value) for e in exceptions),
            "例外規則の優先",
        )

    if _has_polarity_conflict(survivors):
        drop(
            lambda c: strength(c.value) == 1
            and any(
                _opposed(c.value, o.value) and strength(o.value) == 2
                for o in survivors
            ),
            "確定の優先",
        )

    evidence = _fold(survivors)
    value = evidence.collapse()

    if trace_out is not None and _has_polarity_conflict(survivors):
        trace_out.append(
            ConflictResolution(
                atom,
                (),
                (),
                "併合（優先関係なし）",
                value,
                tuple(
                    (c.source_id, c.source_kind, c.value)
                    for c in survivors
                ),
                tension=evidence.hidden_tension,
            )
        )
    return value


# ---------------------------------------------------------------------------
# 変数束縛の探索
# ---------------------------------------------------------------------------

def _condition_satisfied(value: TruthValue | None, expected: TruthValue) -> bool:
    if value is None:
        return False
    if expected is TruthValue.TRUE:
        return value in POSITIVE
    if expected is TruthValue.FALSE:
        return value in NEGATIVE
    return value is expected


def _constraint_value(atom: Atom) -> TruthValue | None:
    evaluation = evaluate_constraint(atom)
    return evaluation.value if evaluation is not None else None


def _match_condition(
    cond: Condition,
    state: dict[Atom, TruthValue],
    bindings: dict[Variable, str],
) -> list[tuple[dict[Variable, str], tuple[Atom, TruthValue]]]:
    """既存束縛を前提に、条件を満たす追加束縛と使用事実を返す。"""
    pattern = cond.atom.substitute(bindings) if cond.atom.variables else cond.atom

    if pattern.is_ground:
        value = _constraint_value(pattern)
        if value is None:
            value = state.get(pattern)
        if cond.is_naf:
            if not _condition_satisfied(value, cond.expected):
                return [(bindings, (pattern, value or TruthValue.UNKNOWN))]
            return []
        if _condition_satisfied(value, cond.expected):
            return [(bindings, (pattern, value))]  # type: ignore[arg-type]
        return []

    if cond.is_naf:
        return []

    matches: list[tuple[dict[Variable, str], tuple[Atom, TruthValue]]] = []
    for ground_atom, value in state.items():
        if not _condition_satisfied(value, cond.expected):
            continue
        extra = unify(pattern, ground_atom)
        if extra is None:
            continue
        merged = _merge_bindings(bindings, extra)
        if merged is not None:
            matches.append((merged, (ground_atom, value)))
    return matches


def _match_rule(
    rule: Rule,
    state: dict[Atom, TruthValue],
) -> list[tuple[dict[Variable, str], tuple[tuple[Atom, TruthValue], ...]]]:
    """規則の全条件を満たす束縛と使用事実列を返す。"""
    partials: list[tuple[dict[Variable, str], tuple[tuple[Atom, TruthValue], ...]]] = [
        ({}, ())
    ]
    for cond in _ordered_conditions(rule.conditions):
        next_partials: list[
            tuple[dict[Variable, str], tuple[tuple[Atom, TruthValue], ...]]
        ] = []
        for bindings, used in partials:
            for next_bindings, used_fact in _match_condition(cond, state, bindings):
                next_partials.append((next_bindings, (*used, used_fact)))
        partials = next_partials
        if not partials:
            break
    return partials


def _ordered_conditions(conditions: tuple[Condition, ...]) -> tuple[Condition, ...]:
    """Evaluate binding facts before constraints, and NAF last."""
    return tuple(
        sorted(
            conditions,
            key=lambda c: (
                2 if c.is_naf else 1 if is_constraint_atom(c.atom) else 0
            ),
        )
    )


def _merge_bindings(
    a: dict[Variable, str], b: dict[Variable, str]
) -> dict[Variable, str] | None:
    merged = dict(a)
    for var, val in b.items():
        if var in merged:
            if merged[var] != val:
                return None
        else:
            merged[var] = val
    return merged


# ---------------------------------------------------------------------------
# 規則発火（変数対応）
# ---------------------------------------------------------------------------

def _evaluate_rules(
    rules: Sequence[Rule],
    state: dict[Atom, TruthValue],
) -> list[Firing]:
    """規則を評価し、全発火を Firing のリストで返す。"""
    firings: list[Firing] = []

    for rule in rules:
        for bindings, used in _match_rule(rule, state):
            ground_conclusion = (
                rule.conclusion.substitute(bindings)
                if rule.conclusion.variables
                else rule.conclusion
            )
            if not ground_conclusion.is_ground:
                continue

            weakened = any(value in PRESUMED for _, value in used)
            value = weaken(rule.value) if weakened else rule.value
            claim = Claim(rule.rule_id, rule.kind, value, used, weakened)
            firings.append(Firing(rule.rule_id, ground_conclusion, claim))

    return firings


# ---------------------------------------------------------------------------
# 推論メイン
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InferenceResult:
    state: dict[Atom, TruthValue]
    trace: tuple[TraceStep, ...]
    rules: tuple[Rule, ...]

    def value_of(self, atom: Atom) -> TruthValue:
        value = self.state.get(atom)
        if value is not None:
            return value
        constraint_value = _constraint_value(atom)
        if constraint_value is not None:
            return constraint_value
        return TruthValue.UNKNOWN

    def query(self, atom: Atom) -> QueryResult:
        if atom.variables:
            return self.query_exists(atom)
        constraint_trace = _constraint_trace(atom)
        if constraint_trace is not None and atom not in self.state:
            step = constraint_trace
            return QueryResult(atom, step.value, (step,), ())
        value = self.value_of(atom)
        missing: tuple[MissingPremise, ...] = ()
        if value is TruthValue.UNKNOWN:
            missing = _missing_premises(atom, self.rules, self.state)
        trace = list(_relevant_trace(atom, self.trace))
        for item in missing:
            step = _constraint_trace(item.atom)
            if step is not None and step not in trace:
                trace.append(step)
        return QueryResult(atom, value, tuple(trace), missing)

    def query_exists(self, atom: Atom) -> QueryResult:
        values = [
            (ground_atom, value)
            for ground_atom, value in self.state.items()
            if unify(atom, ground_atom) is not None
        ]
        query_atom = Atom.make("存在", {"命題": str(atom), "期待": "真"})
        if any(value is TruthValue.TRUE for _atom, value in values):
            return QueryResult(query_atom, TruthValue.TRUE, _traces_for_atoms(values, self.trace), ())
        if any(value is TruthValue.PRESUMED_TRUE for _atom, value in values):
            return QueryResult(query_atom, TruthValue.PRESUMED_TRUE, _traces_for_atoms(values, self.trace), ())
        if values and all(value in NEGATIVE for _atom, value in values):
            return QueryResult(query_atom, TruthValue.FALSE, _traces_for_atoms(values, self.trace), ())
        return QueryResult(query_atom, TruthValue.UNKNOWN, _traces_for_atoms(values, self.trace), ())

    def query_quantified(self, query: QuantifiedQuery) -> QueryResult:
        display_atom = query.display_atom
        domain_values = _domain_values(self.state, query.domain_predicate, query.domain_role)
        if not domain_values:
            missing = (
                MissingPremise(
                    Atom.make(query.domain_predicate, {query.domain_role: query.variable}),
                    query.query_id,
                ),
            )
            return QueryResult(display_atom, TruthValue.UNKNOWN, (), missing)

        evaluated: list[tuple[Atom, TruthValue]] = []
        for value in domain_values:
            atom = query.atom.substitute({query.variable: value})
            evaluated.append((atom, self.value_of(atom)))

        result_value = _evaluate_quantifier(query.quantifier, query.expected, evaluated)
        trace = _traces_for_atoms(evaluated, self.trace)
        missing = tuple(
            MissingPremise(atom, query.query_id)
            for atom, value in evaluated
            if value is TruthValue.UNKNOWN
        )
        if result_value is not TruthValue.UNKNOWN:
            missing = ()
        return QueryResult(display_atom, result_value, trace, missing)


def infer(
    facts: Iterable[Fact],
    rules: Iterable[Rule],
    priorities: Iterable[tuple[str, str]] = (),
) -> InferenceResult:
    facts = tuple(facts)
    rules = tuple(rules)
    prio = frozenset(priorities)

    # 事実 → 初期状態
    claims: dict[Atom, list[Claim]] = defaultdict(list)
    for f in facts:
        claims[f.atom].append(Claim(f.fact_id, KIND_FACT, f.value))

    state: dict[Atom, TruthValue] = {
        atom: _resolve(atom, cs, prio, None)
        for atom, cs in claims.items()
    }

    seen_firings: set[Firing] = set()
    firing_order: list[Firing] = []

    positive_rules = tuple(rule for rule in rules if not rule.has_naf)
    naf_rules = tuple(rule for rule in rules if rule.has_naf)

    state = _saturate_rules(
        positive_rules,
        claims,
        state,
        seen_firings,
        firing_order,
        prio,
    )
    if naf_rules:
        state = _saturate_rules(
            naf_rules,
            claims,
            state,
            seen_firings,
            firing_order,
            prio,
            max_rounds=1,
            require_convergence=False,
        )
        state = _saturate_rules(
            positive_rules,
            claims,
            state,
            seen_firings,
            firing_order,
            prio,
        )

    # 証明列を構築
    trace: list[TraceStep] = []
    for f in facts:
        trace.append(FactAssertion(f.fact_id, f.atom, f.value))

    rule_by_id = {r.rule_id: r for r in rules}
    solver_traces: set[tuple[Atom, TruthValue]] = set()
    for firing in firing_order:
        rule = rule_by_id[firing.rule_id]
        for atom, _value in firing.claim.used:
            solver_step = _constraint_trace(atom)
            if solver_step is None:
                continue
            key = (solver_step.atom, solver_step.value)
            if key in solver_traces:
                continue
            solver_traces.add(key)
            trace.append(solver_step)
        trace.append(
            RuleFiring(
                firing.rule_id,
                rule.kind,
                firing.conclusion_atom,
                firing.claim.value,
                firing.claim.used,
                firing.claim.weakened,
            )
        )

    # 最終状態で全アトムの衝突解決を記録
    for atom in sorted(claims, key=str):
        _resolve(atom, claims[atom], prio, trace)

    return InferenceResult(dict(state), tuple(trace), rules)


def _constraint_trace(atom: Atom) -> SolverEvaluation | None:
    evaluation = evaluate_constraint(atom)
    if evaluation is None:
        return None
    return SolverEvaluation(
        evaluation.solver,
        evaluation.atom,
        evaluation.value,
        evaluation.inputs,
        evaluation.reason,
    )


def _saturate_rules(
    rules: Sequence[Rule],
    claims: dict[Atom, list[Claim]],
    state: dict[Atom, TruthValue],
    seen_firings: set[Firing],
    firing_order: list[Firing],
    priorities: frozenset[tuple[str, str]],
    max_rounds: int = _MAX_ROUNDS,
    require_convergence: bool = True,
) -> dict[Atom, TruthValue]:
    for _round in range(max_rounds):
        prev_state = state.copy()
        added = False

        for firing in _evaluate_rules(rules, state):
            if firing in seen_firings:
                continue
            seen_firings.add(firing)
            firing_order.append(firing)
            claims[firing.conclusion_atom].append(firing.claim)
            added = True

        new_state = {
            atom: _resolve(atom, cs, priorities, None)
            for atom, cs in claims.items()
        }
        state = new_state

        if not added and new_state == prev_state:
            break
    else:
        if not require_convergence:
            return state
        raise EngineError(
            "推論が収束しません。規則が無限に新しい基礎アトムを生成していないか確認してください。"
        )
    return state


# ---------------------------------------------------------------------------
# 不足前提発見
# ---------------------------------------------------------------------------

def _missing_premises(
    goal: Atom,
    rules: Sequence[Rule],
    state: dict[Atom, TruthValue],
    depth: int = _MISSING_DEPTH,
) -> tuple[MissingPremise, ...]:
    found: dict[Atom, MissingPremise] = {}
    visited: set[Atom] = set()

    def walk(atom: Atom, remaining: int) -> None:
        if remaining <= 0 or atom in visited:
            return
        visited.add(atom)
        for rule in rules:
            b: dict[Variable, str] | None = None
            if rule.conclusion.variables and atom.is_ground:
                b = unify(rule.conclusion, atom)
                if b is None:
                    continue
            elif not rule.conclusion.variables and not atom.variables:
                if rule.conclusion != atom:
                    continue
            else:
                continue

            for missing_atom in _missing_conditions_for_rule(rule, state, b or {}):
                if missing_atom not in found:
                    found[missing_atom] = MissingPremise(missing_atom, rule.rule_id)
                if missing_atom.is_ground:
                    walk(missing_atom, remaining - 1)

    walk(goal, depth)
    return tuple(found.values())


def _missing_conditions_for_rule(
    rule: Rule,
    state: dict[Atom, TruthValue],
    initial_bindings: dict[Variable, str],
) -> tuple[Atom, ...]:
    partials: list[dict[Variable, str]] = [dict(initial_bindings)]
    missing: list[Atom] = []

    for cond in _ordered_conditions(rule.conditions):
        next_partials: list[dict[Variable, str]] = []
        for bindings in partials:
            pattern = cond.atom.substitute(bindings) if cond.atom.variables else cond.atom
            matches = _match_condition(cond, state, bindings)
            if matches:
                next_partials.extend(new_bindings for new_bindings, _used in matches)
                continue
            missing_atom = _missing_atom_for_condition(cond, pattern, state)
            if missing_atom is not None and missing_atom not in missing:
                missing.append(missing_atom)
        if next_partials:
            partials = next_partials
    return tuple(missing)


def _missing_atom_for_condition(
    cond: Condition,
    pattern: Atom,
    state: dict[Atom, TruthValue],
) -> Atom | None:
    if cond.is_naf:
        return None
    if is_constraint_atom(pattern):
        if not pattern.is_ground:
            return None
        value = _constraint_value(pattern)
        return pattern if value is TruthValue.UNKNOWN else None
    if not pattern.is_ground:
        return pattern
    value = state.get(pattern, TruthValue.UNKNOWN)
    return pattern if value is TruthValue.UNKNOWN else None


def _domain_values(
    state: dict[Atom, TruthValue],
    domain_predicate: str,
    domain_role: str,
) -> tuple[str, ...]:
    values: set[str] = set()
    for atom, value in state.items():
        if atom.predicate != domain_predicate or value not in POSITIVE:
            continue
        role_value = atom.role(domain_role)
        if role_value is not None and not isinstance(role_value, Variable):
            values.add(str(role_value))
    return tuple(sorted(values))


def _evaluate_quantifier(
    quantifier: str,
    expected: TruthValue,
    evaluated: Sequence[tuple[Atom, TruthValue]],
) -> TruthValue:
    values = tuple(value for _atom, value in evaluated)
    if not values:
        return TruthValue.UNKNOWN

    satisfied = tuple(_condition_satisfied(value, expected) for value in values)
    presumed_satisfied = tuple(_presumed_satisfies(value, expected) for value in values)
    opposed = tuple(_known_opposes(value, expected) for value in values)

    if quantifier == QUANTIFIER_EXISTS:
        if any(_definite_satisfies(value, expected) for value in values):
            return TruthValue.TRUE
        if any(presumed_satisfied):
            return TruthValue.PRESUMED_TRUE
        if any(value in {TruthValue.UNKNOWN, TruthValue.SUSPENDED, TruthValue.CONTRADICTION} for value in values):
            return TruthValue.UNKNOWN
        return TruthValue.FALSE

    if quantifier == QUANTIFIER_FORALL:
        if any(_definite_opposes(value, expected) for value in values):
            return TruthValue.FALSE
        if any(opposed):
            return TruthValue.PRESUMED_FALSE
        if any(value in {TruthValue.UNKNOWN, TruthValue.SUSPENDED, TruthValue.CONTRADICTION} for value in values):
            return TruthValue.UNKNOWN
        if all(satisfied):
            if any(presumed_satisfied):
                return TruthValue.PRESUMED_TRUE
            return TruthValue.TRUE
        return TruthValue.UNKNOWN

    raise EngineError(f"未知の量化子: {quantifier}")


def _definite_satisfies(value: TruthValue, expected: TruthValue) -> bool:
    return (expected is TruthValue.TRUE and value is TruthValue.TRUE) or (
        expected is TruthValue.FALSE and value is TruthValue.FALSE
    )


def _presumed_satisfies(value: TruthValue, expected: TruthValue) -> bool:
    return (expected is TruthValue.TRUE and value is TruthValue.PRESUMED_TRUE) or (
        expected is TruthValue.FALSE and value is TruthValue.PRESUMED_FALSE
    )


def _definite_opposes(value: TruthValue, expected: TruthValue) -> bool:
    return (expected is TruthValue.TRUE and value is TruthValue.FALSE) or (
        expected is TruthValue.FALSE and value is TruthValue.TRUE
    )


def _known_opposes(value: TruthValue, expected: TruthValue) -> bool:
    return _definite_opposes(value, expected) or (
        expected is TruthValue.TRUE and value is TruthValue.PRESUMED_FALSE
    ) or (
        expected is TruthValue.FALSE and value is TruthValue.PRESUMED_TRUE
    )


def _traces_for_atoms(
    atom_values: Sequence[tuple[Atom, TruthValue]],
    trace: Sequence[TraceStep],
) -> tuple[TraceStep, ...]:
    relevant: list[TraceStep] = []
    seen: set[TraceStep] = set()
    for atom, _value in atom_values:
        for step in _relevant_trace(atom, trace):
            if step not in seen:
                seen.add(step)
                relevant.append(step)
    return tuple(relevant)


def _relevant_trace(
    goal: Atom, trace: Sequence[TraceStep]
) -> tuple[TraceStep, ...]:
    relevant: set[Atom] = {goal}
    changed = True
    while changed:
        changed = False
        for step in trace:
            if isinstance(step, RuleFiring) and step.atom in relevant:
                for a in step.used_atoms:
                    if a not in relevant:
                        relevant.add(a)
                        changed = True
    return tuple(s for s in trace if s.atom in relevant)
