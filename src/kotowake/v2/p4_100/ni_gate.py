"""「に」役割候補を比較経路へ通す fail-closed ゲート。

候補の ``operation`` 文字列は監査用の provenance であり、候補を許可する
根拠ではない。候補と規則層出力を型付き AST へ parse し、役割の変更以外を
構造的に拒否する。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from ...jir.annotation_contract import ROLES as _KNOWN_ROLES
from ...jir.ast import AstDocument, AstLiteral, parse_ast
from ...logic.truth_values import TruthValue
from ..typed_candidates import TypedCandidate, ni_values


_QUERY_VALUE = TruthValue.TRUE


class NiSelectionGate:
    """P4-105C の役割候補を AST 差分で決定的に選別する。"""

    name = "ni-role-inventory-v2"
    _ALLOWED = frozenset({"rule", "role_relabel", "role_inject"})

    @classmethod
    def _operations(cls, candidate: TypedCandidate) -> tuple[str, ...]:
        return tuple(part for part in candidate.operation.split("+") if part)

    @classmethod
    def admit(
        cls,
        candidate: TypedCandidate,
        baseline_jir: str,
        sentence: str = "",
    ) -> bool:
        ops = cls._operations(candidate)
        if not ops or not set(ops).issubset(cls._ALLOWED):
            return False
        if not baseline_jir.strip() or not candidate.jir.strip():
            return candidate.jir == baseline_jir
        try:
            baseline = parse_ast(baseline_jir)
            proposed = parse_ast(candidate.jir)
        except Exception:
            return False

        pairs = cls._document_literals(baseline, proposed)
        if pairs is None:
            return False
        evidence = set(ni_values(sentence)) if "role_inject" in ops else set()
        return all(cls._same_literal(before, after, evidence) for before, after in pairs)

    @staticmethod
    def _same_shape(before: AstDocument, after: AstDocument) -> bool:
        return (
            len(before.facts) == len(after.facts)
            and len(before.rules) == len(after.rules)
            and len(before.priorities) == len(after.priorities)
            and len(before.queries) == len(after.queries)
            and len(before.quantified_queries) == len(after.quantified_queries)
            and len(before.focuses) == len(after.focuses)
            and len(before.closed_worlds) == len(after.closed_worlds)
            and before.holes == after.holes
            and before.priorities == after.priorities
        )

    @classmethod
    def _document_literals(
        cls, before: AstDocument, after: AstDocument
    ) -> tuple[tuple[AstLiteral, AstLiteral], ...] | None:
        if not cls._same_shape(before, after):
            return None
        pairs: list[tuple[AstLiteral, AstLiteral]] = []
        for left, right in zip(before.facts, after.facts):
            pairs.append((left.literal, right.literal))
        for left, right in zip(before.rules, after.rules):
            if left.kind != right.kind or len(left.conditions) != len(right.conditions):
                return None
            pairs.extend(zip(left.conditions, right.conditions))
            pairs.append((left.conclusion, right.conclusion))
        for left, right in zip(before.queries, after.queries):
            pairs.append(
                (
                    AstLiteral(left.atom, _QUERY_VALUE),
                    AstLiteral(right.atom, _QUERY_VALUE),
                )
            )
        for left, right in zip(before.quantified_queries, after.quantified_queries):
            if (
                left.quantifier,
                left.variable,
                left.domain_predicate,
                left.domain_role,
                left.expected,
            ) != (
                right.quantifier,
                right.variable,
                right.domain_predicate,
                right.domain_role,
                right.expected,
            ):
                return None
            pairs.append(
                (
                    AstLiteral(left.atom, left.expected),
                    AstLiteral(right.atom, right.expected),
                )
            )
        for left, right in zip(before.focuses, after.focuses):
            if (left.operator, left.role, left.domain_predicate, left.kind) != (
                right.operator,
                right.role,
                right.domain_predicate,
                right.kind,
            ):
                return None
            pairs.append((left.literal, right.literal))
        for left, right in zip(before.closed_worlds, after.closed_worlds):
            if (
                left.domain_predicate,
                left.variable,
                left.domain_role,
            ) != (right.domain_predicate, right.variable, right.domain_role):
                return None
            pairs.append(
                (
                    AstLiteral(left.atom, _QUERY_VALUE),
                    AstLiteral(right.atom, _QUERY_VALUE),
                )
            )
        return tuple(pairs)

    @staticmethod
    def _same_literal(
        before: AstLiteral, after: AstLiteral, evidence: set[str]
    ) -> bool:
        if (before.value, before.mode) != (after.value, after.mode):
            return False
        if (before.atom.predicate, before.atom.modality) != (
            after.atom.predicate,
            after.atom.modality,
        ):
            return False
        if any(role not in _KNOWN_ROLES for role, _ in after.atom.roles):
            return False
        old_values = Counter(value for _role, value in before.atom.roles)
        new_values = Counter(value for _role, value in after.atom.roles)
        if not all(new_values[value] >= count for value, count in old_values.items()):
            return False
        added = new_values - old_values
        return not added or all(value in evidence for value in added.elements())

    def filter(
        self,
        candidates: Iterable[TypedCandidate],
        baseline_jir: str,
        *,
        max_candidates: int,
        sentence: str = "",
    ) -> tuple[TypedCandidate, ...]:
        out: list[TypedCandidate] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate.jir in seen or not self.admit(candidate, baseline_jir, sentence):
                continue
            seen.add(candidate.jir)
            out.append(candidate)
            if len(out) >= max_candidates:
                break
        return tuple(out)
