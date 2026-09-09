"""Offline, injected-FactorGraph demonstration; not a Japanese parser."""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from enum import Enum
from fractions import Fraction
import json
import math

from ..core import (
    Atom, Binding, ConstantRef, EvidenceState, EvidenceVar, FactorGraph,
    FactorId, FactorMode, FactorOrigin, PredicateId, PredicateSignature,
    RoleId, RoleSpec, SortId, SourceId, SymbolId, TableFactor, TruthQuery,
    ValueQuery, ValueVar, VarId,
)
from .mixture import AnswerBatch, Interpretation, evaluate_batch


def _factor(label, scope, logs):
    return TableFactor(FactorId(label), scope, logs,
                       FactorOrigin(SourceId(label), FactorMode.DEDUCTIVE, label))


def _named(label, position, weight):
    var = ValueVar(VarId(label), SortId("name"), (SymbolId("haru"), SymbolId("aki")))
    factor = _factor(label, (var.id,), tuple(0.0 if i == position else -math.inf for i in range(2)))
    return Interpretation(label, FactorGraph((var,), (factor,)), ValueQuery(var), weight)


def _evidence(state):
    sort, role = SortId("entity"), RoleId("subject")
    atom = Atom(PredicateSignature(PredicateId("condition"), (RoleSpec(role, sort),)),
                (Binding(role, ConstantRef(SymbolId("item"), sort)),))
    var = EvidenceVar(VarId("evidence"), atom)
    logs = tuple(0.0 if value is state else -math.inf for value in var.domain)
    return Interpretation("observation", FactorGraph((var,), (_factor("observation", (var.id,), logs),)),
                          TruthQuery(atom), Fraction(1))


def _json_value(value):
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, Enum):
        return value.name
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # Impossible log cells are explicit strings, not invalid JSON.
    return value


def demo_report():
    first = _named("dog1", 0, Fraction(1, 2))
    same = _named("dog2", 0, Fraction(1, 2))
    different = _named("dog2", 1, Fraction(1, 2))
    person = ValueVar(VarId("person_name"), SortId("name"), first.query.variable.domain)
    dog = first.query.variable
    propagated = Interpretation("same_name", FactorGraph((person, dog), (
        _factor("person_named", (person.id,), (0.0, -math.inf)),
        _factor("same_name", (person.id, dog.id), (0.0, -math.inf, -math.inf, 0.0)),
    )), first.query, Fraction(1))
    bad = replace(different, graph=FactorGraph(different.graph.variables, (
        replace(different.graph.factors[0], log_potential=(-math.inf, -math.inf)),
    )))
    cases = (
        ("同名制約から名前を求める", AnswerBatch("name", (propagated,), True)),
        ("犬が二候補でも同名なら回答", AnswerBatch("name", (first, same), True)),
        ("名前が違えば確認", AnswerBatch("name", (first, different), True)),
        ("明示選択した候補だけを入力", AnswerBatch("name", (replace(different, weight=Fraction(1)),), True)),
        ("候補を探し切れていない", AnswerBatch("name", (first,), False)),
        ("片方が不整合でも残りを100%にしない", AnswerBatch("name", (first, bad), True)),
        ("証拠不在を明示入力", AnswerBatch("condition", (_evidence(EvidenceState.N),), True)),
        ("矛盾を明示入力", AnswerBatch("condition", (_evidence(EvidenceState.B),), True)),
    )
    return {
        "schema": "r1-answer-mixture-demo.1",
        "input_mode": "injected_factor_graphs_not_natural_language",
        "notice": "固定FactorGraph入力による候補間統合デモ。日本語の意味解析・学習・コンパイラは未実装。",
        "cases": [
            {"description": description, "result": _json_value(evaluate_batch(
                batch, max_assignments=64, max_total_assignments=256,
            ))}
            for description, batch in cases
        ],
    }


def main():
    print(json.dumps(demo_report(), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
