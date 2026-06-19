"""Dedicated constraint evaluator for L6.

Constraints are represented as ordinary JIR atoms so they can appear in queries
and rule conditions.  This module evaluates only ground constraint atoms.  It
does not infer missing values, generate domains, or replace the symbolic rule
engine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

from .atoms import Atom, Variable
from .truth_values import TruthValue


@dataclass(frozen=True)
class ConstraintSpec:
    predicate: str
    kind: str
    value_type: str
    roles: tuple[str, ...]

    def to_jsonable(self) -> dict[str, object]:
        return {
            "predicate": self.predicate,
            "kind": self.kind,
            "value_type": self.value_type,
            "roles": list(self.roles),
        }

_EQUALITY = frozenset({"同一", "等しい", "異なる"})
_ORDERING = frozenset(
    {
        "以上",
        "以下",
        "超過",
        "未満",
        "より大きい",
        "より小さい",
        "以前",
        "以後",
        "前",
        "後",
        "同日",
    }
)
_DURATION = frozenset({"日数以内", "期間以内"})
_SET = frozenset({"含む", "含まれる", "部分集合", "交差あり", "重複なし", "少なくとも", "高々", "ちょうど"})
_CONSTRAINT_PREDICATES = _EQUALITY | _ORDERING | _DURATION | _SET

CONSTRAINT_REGISTRY: dict[str, ConstraintSpec] = {
    **{
        predicate: ConstraintSpec(predicate, "equality", "scalar", ("左", "右"))
        for predicate in _EQUALITY
    },
    **{
        predicate: ConstraintSpec(predicate, "ordering", "number_or_date", ("左", "右"))
        for predicate in _ORDERING
    },
    **{
        predicate: ConstraintSpec(predicate, "duration", "date_range", ("開始", "終了", "日数"))
        for predicate in _DURATION
    },
    **{
        predicate: ConstraintSpec(predicate, "set", "set_or_cardinality", ("集合", "要素", "個数"))
        for predicate in _SET
    },
}

_NUMBER_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([^\d\s.]*)\s*$")
_DATE_PATTERNS = (
    re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*$"),
    re.compile(r"^\s*(\d{4})/(\d{1,2})/(\d{1,2})\s*$"),
    re.compile(r"^\s*(\d{4})年(\d{1,2})月(\d{1,2})日\s*$"),
)
_NORMALIZE_TRANS = str.maketrans(
    "０１２３４５６７８９，．－／",
    "0123456789,.-/",
)
_UNIT_MULTIPLIERS: dict[str, tuple[str, Decimal]] = {
    "万円": ("円", Decimal("10000")),
    "千円": ("円", Decimal("1000")),
}


@dataclass(frozen=True)
class ConstraintEvaluation:
    atom: Atom
    value: TruthValue
    solver: str
    inputs: tuple[tuple[str, str], ...]
    reason: str


@dataclass(frozen=True)
class _Number:
    value: Decimal
    unit: str = ""


def is_constraint_atom(atom: Atom) -> bool:
    return atom.predicate in CONSTRAINT_REGISTRY


def evaluate_constraint(atom: Atom) -> ConstraintEvaluation | None:
    if not is_constraint_atom(atom):
        return None
    if not atom.is_ground:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "未束縛変数を含む")

    if atom.predicate in _EQUALITY:
        return _evaluate_equality(atom)
    if atom.predicate in _ORDERING:
        return _evaluate_ordering(atom)
    if atom.predicate in _DURATION:
        return _evaluate_duration(atom)
    if atom.predicate in _SET:
        return _evaluate_set(atom)
    return None


def _evaluate_equality(atom: Atom) -> ConstraintEvaluation:
    left, right = _left_right(atom)
    if left is None or right is None:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "左/右が不足")

    result = _compare_values(left, right)
    same = result == 0 if result is not None else str(left) == str(right)
    if atom.predicate == "異なる":
        same = not same
    return _evaluation(atom, _truth(same), "constraint", f"{left} と {right} を比較")


def _evaluate_ordering(atom: Atom) -> ConstraintEvaluation:
    left, right = _left_right(atom)
    if left is None or right is None:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "左/右が不足")

    result = _compare_values(left, right)
    if result is None:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "比較可能な数値または日付ではない")

    pred = atom.predicate
    if pred in {"以上", "以後"}:
        ok = result >= 0
    elif pred in {"以下", "以前"}:
        ok = result <= 0
    elif pred in {"超過", "より大きい", "後"}:
        ok = result > 0
    elif pred in {"未満", "より小さい", "前"}:
        ok = result < 0
    elif pred == "同日":
        ok = result == 0
    else:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", f"未対応の比較述語: {pred}")
    return _evaluation(atom, _truth(ok), "constraint", f"{left} {pred} {right}")


def _evaluate_duration(atom: Atom) -> ConstraintEvaluation:
    start = _role_str(atom, "開始")
    end = _role_str(atom, "終了")
    days = _role_str(atom, "日数") or _role_str(atom, "右")
    if start is None or end is None or days is None:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "開始/終了/日数が不足")

    start_date = _parse_date(start)
    end_date = _parse_date(end)
    limit = _parse_number(days)
    if start_date is None or end_date is None or limit is None:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "日付または日数を解釈できない")
    delta = abs((end_date - start_date).days)
    ok = Decimal(delta) <= limit.value
    return _evaluation(atom, _truth(ok), "constraint", f"{delta}日 <= {limit.value}日")


def _evaluate_set(atom: Atom) -> ConstraintEvaluation:
    pred = atom.predicate
    if pred in {"含む", "含まれる"}:
        set_text = _role_str(atom, "集合") or _role_str(atom, "左")
        element = _role_str(atom, "要素") or _role_str(atom, "右")
        if set_text is None or element is None:
            return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "集合/要素が不足")
        items = _parse_set(set_text)
        return _evaluation(atom, _truth(element in items), "constraint", f"{element} ∈ {set_text}")

    if pred in {"部分集合", "交差あり"}:
        left = _role_str(atom, "左")
        right = _role_str(atom, "右")
        if left is None or right is None:
            return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "左/右集合が不足")
        left_set, right_set = set(_parse_set(left)), set(_parse_set(right))
        ok = left_set <= right_set if pred == "部分集合" else bool(left_set & right_set)
        return _evaluation(atom, _truth(ok), "constraint", f"{left} {pred} {right}")

    set_text = _role_str(atom, "集合") or _role_str(atom, "左")
    if set_text is None:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "集合が不足")
    items = _parse_set(set_text)
    if pred == "重複なし":
        return _evaluation(atom, _truth(len(items) == len(set(items))), "constraint", f"|{set_text}| の重複検査")

    count_text = _role_str(atom, "個数") or _role_str(atom, "右")
    count = _parse_number(count_text or "")
    if count is None:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", "個数を解釈できない")
    size = Decimal(len(items))
    if pred == "少なくとも":
        ok = size >= count.value
    elif pred == "高々":
        ok = size <= count.value
    elif pred == "ちょうど":
        ok = size == count.value
    else:
        return _evaluation(atom, TruthValue.UNKNOWN, "constraint", f"未対応の集合述語: {pred}")
    return _evaluation(atom, _truth(ok), "constraint", f"|{set_text}|={size} {pred} {count.value}")


def _compare_values(left: str, right: str) -> int | None:
    left_date, right_date = _parse_date(left), _parse_date(right)
    if left_date is not None and right_date is not None:
        return _cmp(left_date, right_date)

    left_number, right_number = _parse_number(left), _parse_number(right)
    if left_number is None or right_number is None:
        return None
    if left_number.unit and right_number.unit and left_number.unit != right_number.unit:
        return None
    return _cmp(left_number.value, right_number.value)


def _parse_number(text: str) -> _Number | None:
    text = _normalize_text(text).replace(",", "")
    match = _NUMBER_RE.match(text)
    if match is None:
        return None
    try:
        number = Decimal(match.group(1))
        unit = match.group(2)
        if unit in _UNIT_MULTIPLIERS:
            normalized_unit, multiplier = _UNIT_MULTIPLIERS[unit]
            number *= multiplier
            unit = normalized_unit
        return _Number(number, unit)
    except InvalidOperation:
        return None


def _parse_date(text: str) -> date | None:
    text = _normalize_text(text)
    for pattern in _DATE_PATTERNS:
        match = pattern.match(text)
        if match is None:
            continue
        try:
            return date(*(int(part) for part in match.groups()))
        except ValueError:
            return None
    return None


def _parse_set(text: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in re.split(r"[|/・]", text) if item.strip())


def _normalize_text(text: str) -> str:
    return text.translate(_NORMALIZE_TRANS).strip()


def _left_right(atom: Atom) -> tuple[str | None, str | None]:
    return _role_str(atom, "左"), _role_str(atom, "右")


def _role_str(atom: Atom, role: str) -> str | None:
    value = atom.role(role)
    if value is None or isinstance(value, Variable):
        return None
    return str(value)


def _evaluation(
    atom: Atom,
    value: TruthValue,
    solver: str,
    reason: str,
) -> ConstraintEvaluation:
    return ConstraintEvaluation(
        atom,
        value,
        solver,
        tuple((role, str(value)) for role, value in atom.args),
        reason,
    )


def _truth(value: bool) -> TruthValue:
    return TruthValue.TRUE if value else TruthValue.FALSE


def _cmp(left, right) -> int:
    return (left > right) - (left < right)
