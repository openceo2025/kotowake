"""ターン横断の論理状態。

事実・規則・優先宣言・未回答の質問を保持する。対話は「会話的な推測」ではなく
論理的不足が駆動する（AGENTS.md §11）: 未回答の質問は保持され、後のターンで
事実が足されるたびに再評価される。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..jir.schema import JirDocument, QueryStatement
from ..logic.engine import Fact, InferenceResult, Rule, infer


class StateError(Exception):
    pass


@dataclass
class DialogueState:
    facts: list[Fact] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    priorities: set[tuple[str, str]] = field(default_factory=set)
    pending_queries: list[QueryStatement] = field(default_factory=list)

    @property
    def known_ids(self) -> set[str]:
        return (
            {f.fact_id for f in self.facts}
            | {r.rule_id for r in self.rules}
            | {q.stmt_id for q in self.pending_queries}
        )

    @property
    def known_rule_ids(self) -> set[str]:
        return {r.rule_id for r in self.rules}

    def add_document(self, doc: JirDocument) -> None:
        """検証済みの文書を取り込む。ID重複は validator が弾いている前提で防衛的に検査。"""
        facts, rules, priorities = doc.to_logic()
        new_ids = {f.fact_id for f in facts} | {r.rule_id for r in rules}
        dup = new_ids & self.known_ids
        if dup:
            raise StateError(f"IDが既に登録されています: {sorted(dup)}")
        self.facts.extend(facts)
        self.rules.extend(rules)
        self.priorities.update(priorities)
        self.pending_queries.extend(doc.queries)

    def infer(self) -> InferenceResult:
        return infer(self.facts, self.rules, self.priorities)

    def resolve_query(self, query: QueryStatement) -> None:
        self.pending_queries = [
            q for q in self.pending_queries if q.stmt_id != query.stmt_id
        ]
