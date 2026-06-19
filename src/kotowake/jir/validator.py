"""JIR 文書の検証。

パーサが構文を保証し、validator は意味的整合性を検査する:
ID の一意性、優先宣言の参照先、真理値の使用制約、役割語彙。

NN が JIR を生成するようになったとき（M5）、この validator + 論理エンジンが
出力の自動採点者になる（CLAUDE.md §2.6）。検査を緩めることは学習信号を壊すこと。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..logic.atoms import ROLES, ArgValue
from ..logic.truth_values import TruthValue
from .schema import JirDocument

ERROR = "エラー"
WARNING = "警告"

# 事実として主張できる真理値（保留・矛盾はエンジンの算出結果であり入力ではない）
_ASSERTABLE = frozenset(
    {
        TruthValue.TRUE,
        TruthValue.FALSE,
        TruthValue.PRESUMED_TRUE,
        TruthValue.PRESUMED_FALSE,
        TruthValue.UNKNOWN,
    }
)
# 規則の結論にできる真理値
_CONCLUDABLE = frozenset(
    {
        TruthValue.TRUE,
        TruthValue.FALSE,
        TruthValue.PRESUMED_TRUE,
        TruthValue.PRESUMED_FALSE,
    }
)
# 条件に書ける期待値（M1。M3 で拡張の可能性）
_EXPECTABLE = frozenset({TruthValue.TRUE, TruthValue.FALSE})


@dataclass(frozen=True)
class ValidationIssue:
    level: str  # エラー | 警告
    message: str
    stmt_id: str | None = None

    def __str__(self) -> str:
        where = f"[{self.stmt_id}] " if self.stmt_id else ""
        return f"{self.level}: {where}{self.message}"


class JirValidationError(Exception):
    def __init__(self, issues: list[ValidationIssue]):
        self.issues = issues
        super().__init__("\n".join(str(i) for i in issues))


def validate(
    doc: JirDocument,
    known_ids: Iterable[str] = (),
    known_rule_ids: Iterable[str] = (),
) -> list[ValidationIssue]:
    """検証結果を返す。known_* は対話状態に既に登録済みのID（ターン横断の検査用）。"""
    issues: list[ValidationIssue] = []
    known_ids = set(known_ids)
    known_rule_ids = set(known_rule_ids)

    seen: set[str] = set()
    for stmt_id in doc.statement_ids:
        if stmt_id in seen or stmt_id in known_ids:
            issues.append(ValidationIssue(ERROR, "IDが重複しています", stmt_id))
        seen.add(stmt_id)

    all_rule_ids = known_rule_ids | set(doc.rule_ids)
    for p in doc.priorities:
        for ref in (p.higher, p.lower):
            if ref not in all_rule_ids:
                issues.append(
                    ValidationIssue(ERROR, f"優先宣言が未知の規則 {ref!r} を参照しています")
                )
        if p.higher == p.lower:
            issues.append(ValidationIssue(ERROR, "優先宣言の両辺が同一です"))

    for f in doc.facts:
        if f.value not in _ASSERTABLE:
            issues.append(
                ValidationIssue(
                    ERROR,
                    f"真理値 {f.value} は事実として主張できません（エンジンの算出結果です）",
                    f.stmt_id,
                )
            )
        if not f.atom.is_ground:
            issues.append(
                ValidationIssue(
                    ERROR,
                    f"事実の引数に変数を含めることはできません",
                    f.stmt_id,
                )
            )
        issues.extend(_check_roles(f.atom.args, f.stmt_id))

    for r in doc.rules:
        if r.value not in _CONCLUDABLE:
            issues.append(
                ValidationIssue(ERROR, f"真理値 {r.value} は結論にできません", r.stmt_id)
            )
        condition_vars = frozenset().union(*(c.atom.variables for c in r.conditions))
        unbound_conclusion_vars = r.conclusion.variables - condition_vars
        if unbound_conclusion_vars:
            vars_text = ", ".join(sorted(str(v) for v in unbound_conclusion_vars))
            issues.append(
                ValidationIssue(
                    ERROR,
                    f"結論の変数 {vars_text} は条件で束縛されていません",
                    r.stmt_id,
                )
            )
        for c in r.conditions:
            if c.expected not in _EXPECTABLE:
                issues.append(
                    ValidationIssue(
                        ERROR,
                        f"条件の期待値は 真/偽 のみです（{c.expected} が指定されました）",
                        r.stmt_id,
                    )
                )
            issues.extend(_check_roles(c.atom.args, r.stmt_id))
        issues.extend(_check_roles(r.conclusion.args, r.stmt_id))

    return issues


def _check_roles(
    args: tuple[tuple[str, ArgValue], ...], stmt_id: str
) -> list[ValidationIssue]:
    return [
        ValidationIssue(WARNING, f"役割 {role!r} は推奨語彙にありません", stmt_id)
        for role, _ in args
        if role not in ROLES
    ]


def assert_valid(
    doc: JirDocument,
    known_ids: Iterable[str] = (),
    known_rule_ids: Iterable[str] = (),
) -> list[ValidationIssue]:
    """エラーがあれば JirValidationError。警告のみなら返して続行する。"""
    issues = validate(doc, known_ids, known_rule_ids)
    errors = [i for i in issues if i.level == ERROR]
    if errors:
        raise JirValidationError(errors)
    return issues
