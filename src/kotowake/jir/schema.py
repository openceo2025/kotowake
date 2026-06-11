"""JIR ドキュメントモデル（M1: 正準テキスト形式に対応する範囲）。

AGENTS.md §6 の完全な命題エンティティのうち、M1 では次を表現する:

- 種別: 事実 / 規則 / 例外 / 質問（優先宣言を含む）
- 役割付き引数・様相（可能/義務/禁止）はアトムに内包
- 否定は真理値 偽、推定は真理値 推定真/推定偽 として表現
- 量化（全称/存在/限定）は M3 で追加する

論理エンジンの型への変換は to_logic() が行う。スキーマと論理型の対応は
このファイルだけが知っている（他層はどちらか一方しか触らない）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..logic.atoms import Atom
from ..logic.engine import Condition, Fact, Rule
from ..logic.truth_values import TruthValue

KINDS = ("事実", "規則", "例外", "優先", "質問")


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
class JirDocument:
    facts: tuple[FactStatement, ...] = ()
    rules: tuple[RuleStatement, ...] = ()
    priorities: tuple[PriorityStatement, ...] = ()
    queries: tuple[QueryStatement, ...] = ()

    @property
    def statement_ids(self) -> tuple[str, ...]:
        return tuple(
            s.stmt_id for s in (*self.facts, *self.rules, *self.queries)
        )

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(r.stmt_id for r in self.rules)

    def to_logic(
        self,
    ) -> tuple[tuple[Fact, ...], tuple[Rule, ...], frozenset[tuple[str, str]]]:
        facts = tuple(Fact(f.stmt_id, f.atom, f.value) for f in self.facts)
        rules = tuple(
            Rule(r.stmt_id, r.kind, r.conditions, r.conclusion, r.value)
            for r in self.rules
        )
        priorities = frozenset((p.higher, p.lower) for p in self.priorities)
        return facts, rules, priorities

    def render(self) -> str:
        parts = [
            *(s.render() for s in self.facts),
            *(s.render() for s in self.rules),
            *(s.render() for s in self.priorities),
            *(s.render() for s in self.queries),
        ]
        return "\n".join(parts)
