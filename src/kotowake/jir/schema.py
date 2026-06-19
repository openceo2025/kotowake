"""JIR ドキュメントモデル（v2 正準テキスト形式）。

AGENTS.md §6 の完全な命題エンティティのうち、v2 では次を表現する:

- 種別: 事実 / 規則 / 例外 / 質問（優先宣言を含む）
- 役割付き引数・様相（可能/義務/禁止）はアトムに内包
- 否定は真理値 偽、推定は真理値 推定真/推定偽 として表現
- 量化（全称/存在）、限定、焦点、閉世界宣言

論理エンジンの型への変換は to_logic() が行う。スキーマと論理型の対応は
このファイルだけが知っている（他層はどちらか一方しか触らない）。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..logic.atoms import Atom, Variable
from ..logic.engine import (
    KIND_CLOSED_WORLD,
    KIND_FOCUS,
    Condition,
    Fact,
    MODE_NAF,
    QuantifiedQuery,
    Rule,
)
from ..logic.truth_values import TruthValue, negate

KINDS = ("事実", "規則", "例外", "優先", "質問", "量化", "限定", "焦点", "閉世界")


@dataclass(frozen=True)
class FactStatement:
    stmt_id: str
    atom: Atom
    value: TruthValue
    source_text: str = ""

    def render(self) -> str:
        return f"事実 {self.stmt_id}: {self.atom} = {self.value}"


@dataclass(frozen=True)
class RuleStatement:
    stmt_id: str
    kind: str  # 規則 | 例外
    conditions: tuple[Condition, ...]
    conclusion: Atom
    value: TruthValue
    source_text: str = ""

    def render(self) -> str:
        conds = " かつ ".join(str(c) for c in self.conditions)
        return f"{self.kind} {self.stmt_id}: もし {conds} ならば {self.conclusion} = {self.value}"


@dataclass(frozen=True)
class PriorityStatement:
    higher: str
    lower: str
    source_text: str = ""

    def render(self) -> str:
        return f"優先: {self.higher} > {self.lower}"


@dataclass(frozen=True)
class QueryStatement:
    stmt_id: str
    atom: Atom
    source_text: str = ""

    def render(self) -> str:
        return f"質問 {self.stmt_id}: {self.atom} = ?"


@dataclass(frozen=True)
class QuantifiedQueryStatement:
    stmt_id: str
    quantifier: str
    variable: Variable
    domain_predicate: str
    atom: Atom
    expected: TruthValue
    domain_role: str = "主体"
    source_text: str = ""

    def render(self) -> str:
        return (
            f"量化 {self.stmt_id}: {self.quantifier} {self.variable} "
            f"in {_render_domain(self.domain_predicate, self.domain_role)}: "
            f"{self.atom} = {self.expected}"
        )

    def to_logic(self) -> QuantifiedQuery:
        return QuantifiedQuery(
            self.stmt_id,
            self.quantifier,
            self.variable,
            self.domain_predicate,
            self.atom,
            self.expected,
            self.domain_role,
        )


@dataclass(frozen=True)
class FocusStatement:
    stmt_id: str
    atom: Atom
    value: TruthValue
    operator: str
    role: str = ""
    domain_predicate: str = ""
    source_text: str = ""
    kind: str = "限定"

    def render(self) -> str:
        suffix = (
            f" {self.operator} {self.role} in {self.domain_predicate}"
            if self.role and self.domain_predicate
            else f" {self.operator}"
        )
        return f"{self.kind} {self.stmt_id}: {self.atom} = {self.value}{suffix}"


@dataclass(frozen=True)
class ClosedWorldStatement:
    stmt_id: str
    atom: Atom
    domain_predicate: str
    variable: Variable
    domain_role: str = "主体"
    source_text: str = ""

    def render(self) -> str:
        return (
            f"閉世界 {self.stmt_id}: {self.atom} "
            f"in {_render_domain(self.domain_predicate, self.domain_role)}"
        )


@dataclass(frozen=True)
class JirDocument:
    facts: tuple[FactStatement, ...] = ()
    rules: tuple[RuleStatement, ...] = ()
    priorities: tuple[PriorityStatement, ...] = ()
    queries: tuple[QueryStatement, ...] = ()
    quantified_queries: tuple[QuantifiedQueryStatement, ...] = ()
    focuses: tuple[FocusStatement, ...] = ()
    closed_worlds: tuple[ClosedWorldStatement, ...] = ()

    @property
    def statement_ids(self) -> tuple[str, ...]:
        return tuple(
            s.stmt_id
            for s in (
                *self.facts,
                *self.rules,
                *self.queries,
                *self.quantified_queries,
                *self.focuses,
                *self.closed_worlds,
            )
        )

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(r.stmt_id for r in self.rules) + tuple(
            c.stmt_id for c in self.closed_worlds
        ) + tuple(
            f"{focus.stmt_id}_ONLY"
            for focus in self.focuses
            if focus.operator in {"only", "のみ", "だけ", "しか"}
        )

    def to_logic(
        self,
    ) -> tuple[tuple[Fact, ...], tuple[Rule, ...], frozenset[tuple[str, str]]]:
        facts = tuple(Fact(f.stmt_id, f.atom, f.value) for f in self.facts)
        focus_facts, focus_rules = _focus_to_logic(self.focuses)
        closed_rules = tuple(_closed_world_to_rule(c) for c in self.closed_worlds)
        rules = tuple(
            Rule(r.stmt_id, r.kind, r.conditions, r.conclusion, r.value)
            for r in self.rules
        ) + focus_rules + closed_rules
        priorities = frozenset((p.higher, p.lower) for p in self.priorities)
        return facts + focus_facts, rules, priorities

    def quantified_queries_to_logic(self) -> tuple[QuantifiedQuery, ...]:
        return tuple(q.to_logic() for q in self.quantified_queries)

    def render(self) -> str:
        parts = [
            *(s.render() for s in self.facts),
            *(s.render() for s in self.rules),
            *(s.render() for s in self.priorities),
            *(s.render() for s in self.queries),
            *(s.render() for s in self.quantified_queries),
            *(s.render() for s in self.focuses),
            *(s.render() for s in self.closed_worlds),
        ]
        return "\n".join(parts)


def _focus_to_logic(
    focuses: tuple[FocusStatement, ...],
) -> tuple[tuple[Fact, ...], tuple[Rule, ...]]:
    facts: list[Fact] = []
    rules: list[Rule] = []
    for focus in focuses:
        facts.append(Fact(focus.stmt_id, focus.atom, focus.value))
        if focus.operator not in {"only", "のみ", "だけ", "しか"}:
            continue
        focused_value = focus.atom.role(focus.role)
        if not focus.role or not focus.domain_predicate or focused_value is None:
            continue
        var = Variable(f"{focus.stmt_id}_X")
        pattern_args = {
            role: (var if role == focus.role else value)
            for role, value in focus.atom.args
        }
        conclusion = Atom.make(focus.atom.predicate, pattern_args, focus.atom.modality)
        rules.append(
            Rule(
                f"{focus.stmt_id}_ONLY",
                KIND_FOCUS,
                (
                    Condition(
                        Atom.make(focus.domain_predicate, {"主体": var}),
                        TruthValue.TRUE,
                    ),
                    Condition(
                        Atom.make("同一", {"左": var, "右": str(focused_value)}),
                        TruthValue.FALSE,
                    ),
                ),
                conclusion,
                negate(focus.value),
            )
        )
    return tuple(facts), tuple(rules)


def _render_domain(predicate: str, role: str) -> str:
    return predicate if role == "主体" else f"{predicate}.{role}"


def _closed_world_to_rule(stmt: ClosedWorldStatement) -> Rule:
    return Rule(
        stmt.stmt_id,
        KIND_CLOSED_WORLD,
        (
            Condition(
                Atom.make(stmt.domain_predicate, {stmt.domain_role: stmt.variable}),
                TruthValue.TRUE,
            ),
            Condition(stmt.atom, TruthValue.TRUE, mode=MODE_NAF),
        ),
        stmt.atom,
        TruthValue.FALSE,
    )
