"""前向き連鎖推論エンジン。

設計は CLAUDE.md §2.3-§2.4 に従う:

- M1: 基礎アトム、明示的な真/偽、例外規則、優先度、証明列、不足前提。
- M3: 規則条件・結論に Datalog 変数を許す。ただしここで扱う「偽条件」は
  negation-as-failure ではなく、状態内に明示的な 偽/推定偽 があることを要求する。

M3 の初期実装では半ナイーブ評価や層化否定を急がない。リポジトリの規模では、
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
from .trace import ConflictResolution, FactAssertion, RuleFiring, TraceStep
from .truth_values import (
    NEGATIVE,
    POSITIVE,
    PRESUMED,
    TruthValue,
    merge,
    strength,
    weaken,
)

KIND_FACT = "事実"
KIND_RULE = "規則"
KIND_EXCEPTION = "例外"

_MAX_ROUNDS = 200
_MISSING_DEPTH = 5


class EngineError(Exception):
    pass


@dataclass(frozen=True)
class Condition:
    atom: Atom
    expected: TruthValue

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
            value = _fold(winners)
            trace_out.append(
                ConflictResolution(
                    atom,
                    tuple(dict.fromkeys(c.source_id for c in winners)),
                    tuple(dict.fromkeys(c.source_id for c in losers)),
                    reason,
                    value,
                )
            )

    def _fold(cs: Sequence[Claim]) -> TruthValue:
        value = TruthValue.UNKNOWN
        for c in cs:
            value = merge(value, c.value)
        return value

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
        facts = [c for c in survivors if c.source_kind == KIND_FACT]
        drop(
            lambda c: c.source_kind != KIND_FACT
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

    value = _fold(survivors)

    if trace_out is not None and _has_polarity_conflict(survivors):
        trace_out.append(
            ConflictResolution(atom, (), (), "併合（優先関係なし）", value)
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


def _match_condition(
    cond: Condition,
    state: dict[Atom, TruthValue],
    bindings: dict[Variable, str],
) -> list[tuple[dict[Variable, str], tuple[Atom, TruthValue]]]:
    """既存束縛を前提に、条件を満たす追加束縛と使用事実を返す。"""
    pattern = cond.atom.substitute(bindings) if cond.atom.variables else cond.atom

    if pattern.is_ground:
        value = state.get(pattern)
        if _condition_satisfied(value, cond.expected):
            return [(bindings, (pattern, value))]  # type: ignore[arg-type]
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
    for cond in rule.conditions:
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
        return self.state.get(atom, TruthValue.UNKNOWN)

    def query(self, atom: Atom) -> QueryResult:
        value = self.value_of(atom)
        missing: tuple[MissingPremise, ...] = ()
        if value is TruthValue.UNKNOWN:
            missing = _missing_premises(atom, self.rules, self.state)
        return QueryResult(atom, value, _relevant_trace(atom, self.trace), missing)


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

    # 証明列用の記録
    seen_firings: set[Firing] = set()
    firing_order: list[Firing] = []

    for _round in range(_MAX_ROUNDS):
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
            atom: _resolve(atom, cs, prio, None)
            for atom, cs in claims.items()
        }
        state = new_state

        if not added and new_state == prev_state:
            break
    else:
        raise EngineError(
            "推論が収束しません。規則が無限に新しい基礎アトムを生成していないか確認してください。"
        )

    # 証明列を構築
    trace: list[TraceStep] = []
    for f in facts:
        trace.append(FactAssertion(f.fact_id, f.atom, f.value))

    rule_by_id = {r.rule_id: r for r in rules}
    for firing in firing_order:
        rule = rule_by_id[firing.rule_id]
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

            for cond in rule.conditions:
                ground_cond = cond.atom.substitute(b) if b else cond.atom
                if not ground_cond.is_ground:
                    continue
                v = state.get(ground_cond, TruthValue.UNKNOWN)
                if v is not TruthValue.UNKNOWN:
                    continue
                if ground_cond not in found:
                    found[ground_cond] = MissingPremise(ground_cond, rule.rule_id)
                walk(ground_cond, remaining - 1)

    walk(goal, depth)
    return tuple(found.values())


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
