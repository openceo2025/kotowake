"""前向き連鎖推論エンジン（M1: 基礎項のみ・変数なし）。

設計は CLAUDE.md §2.3-§2.4 に従う:

- 素朴な飽和ループ（M1 の規模では十分。M3 の変数導入時に半ナイーブ化する）
- 衝突解決の優先順位:
    1. 明示的優先宣言（優先: R2 > R1）
    2. 明示事実 > 導出結果
    3. 例外規則 > 通常規則
    4. 確定 > 推定
    5. どれでも解決しなければ併合表（真⊕偽=矛盾、推定真⊕推定偽=保留）
- 推定の伝播: 結論の強度 = min(全条件の強度)。推定条件から発火した結論は推定どまり
- 不足前提発見: ゴールを結論しうる規則を遡り、不明な葉条件を収集して返す
- すべての導出・衝突解決を Trace に記録する。Trace を捨てる変更は禁止
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .atoms import Atom
from .trace import ConflictResolution, FactAssertion, RuleFiring, TraceStep
from .truth_values import (
    NEGATIVE,
    POSITIVE,
    TruthValue,
    merge,
    strength,
    weaken,
)

KIND_FACT = "事実"
KIND_RULE = "規則"
KIND_EXCEPTION = "例外"

_MAX_ROUNDS = 100
_MISSING_DEPTH = 5


class EngineError(Exception):
    pass


@dataclass(frozen=True)
class Condition:
    """規則の条件。expected は 真 または 偽（validator が保証する）。

    expected=真 は状態値 真/推定真 で満たされ、expected=偽 は 偽/推定偽 で満たされる。
    推定で満たされた場合、結論は推定に弱化される。
    """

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
    kind: str  # 規則 | 例外
    conditions: tuple[Condition, ...]
    conclusion: Atom
    value: TruthValue


@dataclass(frozen=True)
class Claim:
    """あるアトムの真理値に対する1つの主張（事実または規則発火）。"""

    source_id: str
    source_kind: str  # 事実 | 規則 | 例外
    value: TruthValue
    used: tuple[tuple[Atom, TruthValue], ...] = ()
    weakened: bool = False


@dataclass(frozen=True)
class MissingPremise:
    atom: Atom
    via_rule: str  # この前提を必要としている規則ID


@dataclass(frozen=True)
class QueryResult:
    atom: Atom
    value: TruthValue
    trace: tuple[TraceStep, ...]
    missing: tuple[MissingPremise, ...]

    @property
    def determined(self) -> bool:
        return self.value is not TruthValue.UNKNOWN


def _condition_strength(state_value: TruthValue | None, expected: TruthValue) -> int | None:
    """条件が満たされるならその強度（2=確定, 1=推定）、満たされないなら None。"""
    if state_value is None:
        return None
    if expected is TruthValue.TRUE:
        return strength(state_value) if state_value in POSITIVE else None
    if expected is TruthValue.FALSE:
        return strength(state_value) if state_value in NEGATIVE else None
    # 真/偽以外の expected は完全一致のみ（validator はここに来る前に弾く）
    return strength(state_value) if state_value is expected else None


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
    """1アトムへの全主張を衝突解決し最終真理値を返す。

    trace_out が与えられたときのみ衝突解決ステップを記録する
    （飽和ループ中は記録せず、収束後の最終パスでのみ記録するため）。
    """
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

    # 段階1: 明示的優先宣言。相反する主張のうち、優先宣言で負ける側を落とす。
    if _has_polarity_conflict(survivors):
        drop(
            lambda c: any(
                _opposed(c.value, o.value)
                and (o.source_id, c.source_id) in priorities
                for o in survivors
            ),
            "明示的優先",
        )

    # 段階2: 明示事実 > 導出結果
    if _has_polarity_conflict(survivors):
        facts = [c for c in survivors if c.source_kind == KIND_FACT]
        drop(
            lambda c: c.source_kind != KIND_FACT
            and any(_opposed(c.value, f.value) for f in facts),
            "事実の優先",
        )

    # 段階3: 例外規則 > 通常規則
    if _has_polarity_conflict(survivors):
        exceptions = [c for c in survivors if c.source_kind == KIND_EXCEPTION]
        drop(
            lambda c: c.source_kind == KIND_RULE
            and any(_opposed(c.value, e.value) for e in exceptions),
            "例外規則の優先",
        )

    # 段階4: 確定 > 推定
    if _has_polarity_conflict(survivors):
        drop(
            lambda c: strength(c.value) == 1
            and any(_opposed(c.value, o.value) and strength(o.value) == 2 for o in survivors),
            "確定の優先",
        )

    value = _fold(survivors)

    # ここまでで解決できなかった相反は併合表の結果（矛盾/保留）として記録する。
    if trace_out is not None and _has_polarity_conflict(survivors):
        trace_out.append(
            ConflictResolution(
                atom,
                (),
                (),
                "併合（優先関係なし）",
                value,
            )
        )
    return value


def _firings(rules: Sequence[Rule], state: dict[Atom, TruthValue]) -> dict[str, Claim]:
    """現在の状態で発火する規則の主張を (規則ID → Claim) で返す。"""
    out: dict[str, Claim] = {}
    for rule in rules:
        strengths: list[int] = []
        used: list[tuple[Atom, TruthValue]] = []
        for cond in rule.conditions:
            s = _condition_strength(state.get(cond.atom), cond.expected)
            if s is None:
                break
            strengths.append(s)
            used.append((cond.atom, state[cond.atom]))
        else:
            weakened = min(strengths) == 1 if strengths else False
            value = weaken(rule.value) if weakened else rule.value
            out[rule.rule_id] = Claim(
                rule.rule_id, rule.kind, value, tuple(used), weakened
            )
    return out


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
    """事実集合を規則で飽和させ、最終状態と証明列を返す。

    priorities は (優先する規則ID, 劣後する規則ID) の集合。
    収束しない場合（規則が自身の条件を覆す等の病的構成）は EngineError。
    """
    facts = tuple(facts)
    rules = tuple(rules)
    prio = frozenset(priorities)

    fact_claims: dict[Atom, list[Claim]] = {}
    for f in facts:
        fact_claims.setdefault(f.atom, []).append(
            Claim(f.fact_id, KIND_FACT, f.value)
        )

    # 飽和ループ: state_{n+1} = resolve(事実 + state_n で発火する規則の主張)
    state: dict[Atom, TruthValue] = {
        atom: _resolve(atom, cs, prio, None) for atom, cs in fact_claims.items()
    }
    firing_order: list[str] = []  # 規則IDの初出順（証明列の提示順に使う）
    firings: dict[str, Claim] = {}
    for _ in range(_MAX_ROUNDS):
        firings = _firings(rules, state)
        for rule_id in firings:
            if rule_id not in firing_order:
                firing_order.append(rule_id)
        all_claims: dict[Atom, list[Claim]] = {
            atom: list(cs) for atom, cs in fact_claims.items()
        }
        rule_by_id = {r.rule_id: r for r in rules}
        for rule_id, claim in firings.items():
            all_claims.setdefault(rule_by_id[rule_id].conclusion, []).append(claim)
        new_state = {
            atom: _resolve(atom, cs, prio, None) for atom, cs in all_claims.items()
        }
        if new_state == state:
            break
        state = new_state
    else:
        raise EngineError(
            "推論が収束しません。規則が自身の条件を覆す構成になっていないか確認してください。"
        )

    # 最終パス: 安定状態に対して証明列を構築する。
    trace: list[TraceStep] = []
    for f in facts:
        trace.append(FactAssertion(f.fact_id, f.atom, f.value))
    rule_by_id = {r.rule_id: r for r in rules}
    final_firings = _firings(rules, state)
    final_claims: dict[Atom, list[Claim]] = {
        atom: list(cs) for atom, cs in fact_claims.items()
    }
    for rule_id in firing_order:
        claim = final_firings.get(rule_id)
        if claim is None:
            continue  # 途中ラウンドで発火したが最終状態では成立しない
        rule = rule_by_id[rule_id]
        trace.append(
            RuleFiring(rule_id, rule.kind, rule.conclusion, claim.value, claim.used, claim.weakened)
        )
        final_claims.setdefault(rule.conclusion, []).append(claim)
    for atom in sorted(final_claims, key=str):
        _resolve(atom, final_claims[atom], prio, trace)

    return InferenceResult(dict(state), tuple(trace), rules)


def _missing_premises(
    goal: Atom,
    rules: Sequence[Rule],
    state: dict[Atom, TruthValue],
    depth: int = _MISSING_DEPTH,
) -> tuple[MissingPremise, ...]:
    """ゴールを結論しうる規則を遡り、不明な条件アトムを収集する（軽量アブダクション）。"""
    found: dict[Atom, MissingPremise] = {}
    visited: set[Atom] = set()

    def walk(atom: Atom, remaining: int) -> None:
        if remaining <= 0 or atom in visited:
            return
        visited.add(atom)
        for rule in rules:
            if rule.conclusion != atom:
                continue
            for cond in rule.conditions:
                v = state.get(cond.atom, TruthValue.UNKNOWN)
                if v is not TruthValue.UNKNOWN:
                    continue
                if cond.atom not in found:
                    found[cond.atom] = MissingPremise(cond.atom, rule.rule_id)
                walk(cond.atom, remaining - 1)

    walk(goal, depth)
    return tuple(found.values())


def _relevant_trace(
    goal: Atom, trace: Sequence[TraceStep]
) -> tuple[TraceStep, ...]:
    """ゴールの導出に寄与したステップだけを抽出する（提示用。全証明列は捨てない）。"""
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
